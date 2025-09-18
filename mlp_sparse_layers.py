import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SparseMLP(nn.Module):
    
    def __init__(self, in_features, out_features, bias=True, sparsity_config=None):
        super(SparseMLP, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
               
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
               
        self.sparsity_config = sparsity_config or {}
        self.weight_sparsity = self.sparsity_config.get('weight_sparsity', 0.0)
        self.activation_sparsity = self.sparsity_config.get('activation_sparsity', 0.0)
        self.sparsity_method = self.sparsity_config.get('method', 'constant')
                          
        self.magnitude_ratio = float(self.sparsity_config.get('importance_magnitude_ratio', 0.7))
        self.gradient_ratio = float(self.sparsity_config.get('importance_gradient_ratio', 0.3))
                                                         
        self.activation_sparsity_mode = self.sparsity_config.get('activation_sparsity_mode', 'uniform')
                       
        self.layer_index = self.sparsity_config.get('layer_index', 0)
                       
        self.total_layers = self.sparsity_config.get('total_layers', 1)
                           
        self.layered_threshold_ratio = self.sparsity_config.get('layered_threshold_ratio', 0.35)
                           
        self.target_activation_sparsity = self.sparsity_config.get('target_activation_sparsity', 0.4)
                 
        self.topk_period = int(self.sparsity_config.get('topk_period', 20))
                                                                    
        self.sparsity_phase = 'warmup'
                   
        self.freeze_masks = False
        
               
        self.register_buffer('weight_mask', torch.ones_like(self.linear.weight))
                                     
        self.register_buffer('last_wt_threshold', torch.tensor(0.0))
        self.register_buffer('period_counter', torch.tensor(0, dtype=torch.long))
                                      
        self.register_buffer('weight_gradients', torch.zeros_like(self.linear.weight))
        
                 
        if self.weight_sparsity > 0:
            self._init_weight_mask()
    
    def update_gradients(self):
        if self.sparsity_method == 'magnitude_gradient' and self.linear.weight.grad is not None:
                             
            alpha = 0.1        
            self.weight_gradients.mul_(1 - alpha).add_(self.linear.weight.grad.abs(), alpha=alpha)
    
    def _init_weight_mask(self):
        if self.freeze_masks:
            return
        with torch.no_grad():
            if self.sparsity_method == 'constant':
                         
                mask = torch.ones_like(self.linear.weight)
                num_zeros = int(self.weight_sparsity * mask.numel())
                if num_zeros > 0:
                    indices = torch.randperm(mask.numel())[:num_zeros]
                    mask.view(-1)[indices] = 0
                self.weight_mask.copy_(mask)
                                 
                self.last_wt_threshold.copy_(torch.tensor(0.0))
            
            elif self.sparsity_method == 'erdos_renyi':
                                    
                prob = 1.0 - self.weight_sparsity
                mask = torch.bernoulli(torch.full_like(self.linear.weight, prob))
                self.weight_mask.copy_(mask)
                                 
                self.last_wt_threshold.copy_(torch.tensor(0.0))
            
            elif self.sparsity_method == 'magnitude':
                                    
                weight_abs = torch.abs(self.linear.weight)
                k_keep = max(int((1.0 - self.weight_sparsity) * weight_abs.numel()), 1)
                if k_keep >= weight_abs.numel():
                    threshold = torch.tensor(0.0, device=weight_abs.device, dtype=weight_abs.dtype)
                    mask = torch.ones_like(self.linear.weight)
                else:
                    threshold = torch.topk(weight_abs.view(-1), k_keep, largest=True)[0][-1]
                    mask = (weight_abs >= threshold).to(weight_abs.dtype)
                self.weight_mask.copy_(mask)
                self.last_wt_threshold.copy_(threshold)
            
            elif self.sparsity_method == 'magnitude_gradient':
                                    
                weight_abs = torch.abs(self.linear.weight)
                gradient_abs = self.weight_gradients
                
                                 
                weight_norm = weight_abs / (weight_abs.max() + 1e-8)
                gradient_norm = gradient_abs / (gradient_abs.max() + 1e-8)
                
                                                    
                alpha = self.magnitude_ratio
                beta = self.gradient_ratio
                combined_importance = alpha * weight_norm + beta * gradient_norm
                
                k_keep = max(int((1.0 - self.weight_sparsity) * combined_importance.numel()), 1)
                if k_keep >= combined_importance.numel():
                    threshold = torch.tensor(0.0, device=combined_importance.device, dtype=combined_importance.dtype)
                    mask = torch.ones_like(self.linear.weight)
                else:
                    threshold = torch.topk(combined_importance.view(-1), k_keep, largest=True)[0][-1]
                    mask = (combined_importance >= threshold).to(combined_importance.dtype)
                
                self.weight_mask.copy_(mask)
                self.last_wt_threshold.copy_(threshold)
            
            else:
                                 
                self.sparsity_method = 'magnitude'
                self._init_weight_mask()
    
    def update_weight_mask(self, current_sparsity):
                 
        sparsity_changed = (current_sparsity != float(self.weight_sparsity))
        self.weight_sparsity = float(current_sparsity)
        if self.freeze_masks:
            return
                                                          
        if self.sparsity_phase == 'warmup':
            self._init_weight_mask()
            self.period_counter.zero_()
        elif self.sparsity_phase in ('progressive',):
            if sparsity_changed:
                                       
                self._init_weight_mask()
                self.period_counter.zero_()
            else:
                                      
                self.period_counter.add_(1)
                if int(self.period_counter.item()) % max(self.topk_period, 1) == 0:
                    self._init_weight_mask()
        elif self.sparsity_phase == 'stable_training':
                       
            self.freeze_masks = True
    
    def _calculate_layered_activation_sparsity(self, average_sparsity, strategy='linear'):
        if self.activation_sparsity_mode == 'uniform':
            return average_sparsity
        
                
        threshold = self.target_activation_sparsity * self.layered_threshold_ratio
        
                                   
        if average_sparsity < threshold:
            return average_sparsity
        
                            
        if strategy == 'linear':
                                
            min_ratio = 0.5           
            max_ratio = 1.5           
            
            if self.total_layers <= 1:
                return average_sparsity
            
                      
            ratio = min_ratio + (max_ratio - min_ratio) * self.layer_index / (self.total_layers - 1)
            
                            
            total_ratio = (min_ratio + max_ratio) * self.total_layers / 2
            scale_factor = average_sparsity / (total_ratio / self.total_layers)
            
            return scale_factor * ratio
        
        elif strategy == 'exponential':
                    
            exponential_base = 1.2
            weight = exponential_base ** self.layer_index
            
                        
            total_weight = sum(exponential_base ** i for i in range(self.total_layers))
            normalized_weight = weight / (total_weight / self.total_layers)
            
            return average_sparsity * normalized_weight
        
        elif strategy == 'adaptive':
                                             
            low_sparsity_layers = max(1, int(self.total_layers * 0.3))
            
            if self.layer_index < low_sparsity_layers:
                           
                base_sparsity = average_sparsity * 0.6
            else:
                           
                base_sparsity = average_sparsity * 1.4
            
                             
            return base_sparsity
        
        else:
            return average_sparsity
    
    def apply_activation_sparsity(self, x):
        if self.activation_sparsity <= 0 or not self.training:
            return x
        
                        
        if self.activation_sparsity_mode == 'layered':
            actual_sparsity = self._calculate_layered_activation_sparsity(self.activation_sparsity)
        else:
            actual_sparsity = self.activation_sparsity
        
                     
        actual_sparsity = max(0.0, min(1.0, actual_sparsity))
        
        if actual_sparsity <= 0:
            return x
        
        features = x.size(1)
        keep = max(int((1.0 - actual_sparsity) * features), 1)
        if keep >= features:
            return x
        
                                
        _, top_indices = torch.topk(torch.abs(x), keep, dim=1)
        mask = torch.zeros_like(x)
        mask.scatter_(1, top_indices, 1.0)
        return x * mask
    
    def forward(self, x):
                 
        sparse_weight = self.linear.weight * self.weight_mask
        
                
        output = F.linear(x, sparse_weight, self.linear.bias)
        
                        
        output = self.apply_activation_sparsity(output)
        
        return output
    
    def update_activation_sparsity(self, new_sparsity):
        self.activation_sparsity = float(new_sparsity)
    
    def update_layer_info(self, layer_index, total_layers):
        self.layer_index = layer_index
        self.total_layers = total_layers
    
    def get_actual_activation_sparsity(self):
        if self.activation_sparsity_mode == 'layered':
            return self._calculate_layered_activation_sparsity(self.activation_sparsity)
        else:
            return self.activation_sparsity
    
    def get_sparsity_stats(self):
        weight_zeros = (self.weight_mask == 0).sum().item()
        weight_total = self.weight_mask.numel()
        weight_sparsity_actual = weight_zeros / weight_total
        
                   
        actual_activation_sparsity = self.get_actual_activation_sparsity() if self.training else 0.0
        
        return {
            'weight_sparsity': weight_sparsity_actual,
            'activation_sparsity': actual_activation_sparsity,
            'activation_sparsity_mode': self.activation_sparsity_mode,
            'layer_index': self.layer_index,
            'weight_zeros': weight_zeros,
            'weight_total': weight_total,
            'dense_weights': weight_total - weight_zeros
        }


class MLPSparsityScheduler:
    
    def __init__(self, initial_weight_sparsity=0.0, final_weight_sparsity=0.8,
                 initial_activation_sparsity=0.0, final_activation_sparsity=0.4,
                 warmup_rounds=10, total_rounds=100, schedule_type='linear',
                 activation_sparsity_mode='uniform'):
                
        self.initial_weight_sparsity = initial_weight_sparsity
        self.final_weight_sparsity = final_weight_sparsity
                
        self.initial_activation_sparsity = initial_activation_sparsity
        self.final_activation_sparsity = final_activation_sparsity
              
        self.warmup_rounds = warmup_rounds
        self.total_rounds = total_rounds
        self.schedule_type = schedule_type
                
        self.activation_sparsity_mode = activation_sparsity_mode
    
    def get_weight_sparsity(self, current_round):
        if current_round < self.warmup_rounds:
            return self.initial_weight_sparsity
        
        if current_round >= self.total_rounds:
            return self.final_weight_sparsity
        
        progress = (current_round - self.warmup_rounds) / (self.total_rounds - self.warmup_rounds)
        
        if self.schedule_type == 'linear':
            sparsity = self.initial_weight_sparsity + progress * (self.final_weight_sparsity - self.initial_weight_sparsity)
        elif self.schedule_type == 'cosine':
            sparsity = self.final_weight_sparsity - (self.final_weight_sparsity - self.initial_weight_sparsity) *\
                       (1 + math.cos(math.pi * progress)) / 2
        elif self.schedule_type == 'exponential':
            sparsity = self.final_weight_sparsity - (self.final_weight_sparsity - self.initial_weight_sparsity) *\
                       math.exp(-5 * progress)
        else:
            sparsity = self.final_weight_sparsity
        
        return sparsity
    
    def get_activation_sparsity(self, current_round):
        if current_round < self.warmup_rounds:
            return self.initial_activation_sparsity
        
        if current_round >= self.total_rounds:
            return self.final_activation_sparsity
        
        progress = (current_round - self.warmup_rounds) / (self.total_rounds - self.warmup_rounds)
        
        if self.schedule_type == 'linear':
            sparsity = self.initial_activation_sparsity + progress * (self.final_activation_sparsity - self.initial_activation_sparsity)
        elif self.schedule_type == 'cosine':
            sparsity = self.final_activation_sparsity - (self.final_activation_sparsity - self.initial_activation_sparsity) *\
                       (1 + math.cos(math.pi * progress)) / 2
        elif self.schedule_type == 'exponential':
            sparsity = self.final_activation_sparsity - (self.final_activation_sparsity - self.initial_activation_sparsity) *\
                       math.exp(-5 * progress)
        else:
            sparsity = self.final_activation_sparsity
        
        return sparsity
    
    def get_sparsity(self, current_round):
        return self.get_weight_sparsity(current_round)
    
    def update_model_sparsity(self, model, current_round):
        target_weight_sparsity = self.get_weight_sparsity(current_round)
        target_activation_sparsity = self.get_activation_sparsity(current_round)
        
                     
        layer_index = 0
        total_fc_layers = len([m for m in model.modules() if isinstance(m, SparseMLP)])
        
        for module in model.modules():
            if isinstance(module, SparseMLP):
                         
                module.update_weight_mask(target_weight_sparsity)
                         
                module.update_activation_sparsity(target_activation_sparsity)
                                 
                module.update_layer_info(layer_index, total_fc_layers)
                          
                module.activation_sparsity_mode = self.activation_sparsity_mode
                layer_index += 1
        
        return target_weight_sparsity, target_activation_sparsity


def compute_mlp_sparsity_stats(model):
    total_mlp_params = 0
    sparse_mlp_params = 0
    mlp_layer_stats = {}
    
                 
    for i, layer in enumerate(model.fc_layers):
        if isinstance(layer, SparseMLP):
            stats = layer.get_sparsity_stats()
            total_mlp_params += stats['weight_total']
            sparse_mlp_params += stats['weight_zeros']
            mlp_layer_stats[f'fc_layer_{i}'] = stats
        else:
                          
            param_count = layer.weight.numel()
            total_mlp_params += param_count
            mlp_layer_stats[f'fc_layer_{i}'] = {
                'weight_sparsity': 0.0,
                'weight_total': param_count,
                'weight_zeros': 0
            }
    
           
    if isinstance(model.affine_output, SparseMLP):
        stats = model.affine_output.get_sparsity_stats()
        total_mlp_params += stats['weight_total']
        sparse_mlp_params += stats['weight_zeros']
        mlp_layer_stats['output_layer'] = stats
    else:
                        
        param_count = model.affine_output.weight.numel()
        total_mlp_params += param_count
        mlp_layer_stats['output_layer'] = {
            'weight_sparsity': 0.0,
            'weight_total': param_count,
            'weight_zeros': 0
        }
    
              
    overall_mlp_sparsity = sparse_mlp_params / total_mlp_params if total_mlp_params > 0 else 0.0
    
                      
    embedding_params = 0
    if hasattr(model, 'embedding_user'):
        embedding_params += model.embedding_user.weight.numel()
    if hasattr(model, 'embedding_item'):
        embedding_params += model.embedding_item.weight.numel()
    
    return {
        'mlp_sparsity': overall_mlp_sparsity,
        'mlp_total_params': total_mlp_params,
        'mlp_sparse_params': sparse_mlp_params,
        'embedding_params': embedding_params,
        'details': mlp_layer_stats
    }


def compute_mlp_flop_reduction(model, input_size, batch_size=1):
    total_flops = 0
    sparse_flops = 0
    
    current_size = input_size
    
                       
    for layer in model.fc_layers:
        if isinstance(layer, SparseMLP):
                          
            layer_flops = batch_size * current_size * layer.out_features
            total_flops += layer_flops
            
                         
            stats = layer.get_sparsity_stats()
            weight_density = 1.0 - stats['weight_sparsity']
            activation_density = 1.0 - stats['activation_sparsity']
            sparse_layer_flops = layer_flops * weight_density * activation_density
            sparse_flops += sparse_layer_flops
            
            current_size = int(layer.out_features * activation_density)
        else:
                  
            layer_flops = batch_size * current_size * layer.out_features
            total_flops += layer_flops
            sparse_flops += layer_flops
            current_size = layer.out_features
    
                 
    if isinstance(model.affine_output, SparseMLP):
        layer_flops = batch_size * current_size * 1
        total_flops += layer_flops
        
        stats = model.affine_output.get_sparsity_stats()
        weight_density = 1.0 - stats['weight_sparsity']
        sparse_layer_flops = layer_flops * weight_density
        sparse_flops += sparse_layer_flops
    else:
        layer_flops = batch_size * current_size * 1
        total_flops += layer_flops
        sparse_flops += layer_flops
    
    flop_reduction = (total_flops - sparse_flops) / total_flops if total_flops > 0 else 0.0
    return flop_reduction, total_flops, sparse_flops
