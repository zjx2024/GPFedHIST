import torch
from engine import Engine
from utils import use_cuda, resume_checkpoint
from mlp_sparse_layers import SparseMLP, MLPSparsityScheduler, compute_mlp_sparsity_stats, compute_mlp_flop_reduction
from simple_progressive_scheduler import SimpleProgressiveScheduler
import logging


class MLP(torch.nn.Module):
    def __init__(self, config):
        super(MLP, self).__init__()
        self.config = config
        self.num_users = config['num_users']
        self.num_items = config['num_items']
        self.latent_dim = config['latent_dim']
        
                           
        self.use_swat = config.get('use_swat', False)
        self.mlp_weight_sparsity = config.get('mlp_weight_sparsity', 0.0)
        self.mlp_activation_sparsity = config.get('mlp_activation_sparsity', 0.0)
        self.sparsity_method = config.get('sparsity_method', 'constant')

                                  
        self.embedding_user = torch.nn.Embedding(num_embeddings=1, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)

                          
        self.fc_layers = torch.nn.ModuleList()
        total_fc_layers = len(config['layers']) - 1         
        for idx, (in_size, out_size) in enumerate(zip(config['layers'][:-1], config['layers'][1:])):
            if self.use_swat:
                                        
                                 
                magnitude_ratio = config.get('importance_magnitude_ratio', 0.7)
                gradient_ratio = config.get('importance_gradient_ratio', 0.3)

                mlp_sparsity_config = {
                    'weight_sparsity': 0.0,                   
                    'activation_sparsity': 0.0,                     
                    'method': self.sparsity_method,
                    'topk_period': config.get('topk_period', 20),
                    'activation_sparsity_mode': config.get('activation_sparsity_mode', 'uniform'),
                    'layer_index': idx,
                    'total_layers': total_fc_layers,
                    'layered_threshold_ratio': config.get('layered_threshold_ratio', 0.35),
                    'target_activation_sparsity': config.get('mlp_activation_sparsity', 0.4),
                    'importance_magnitude_ratio': magnitude_ratio,
                    'importance_gradient_ratio': gradient_ratio
                }
                self.fc_layers.append(SparseMLP(in_size, out_size, sparsity_config=mlp_sparsity_config))
            else:
                self.fc_layers.append(torch.nn.Linear(in_size, out_size))

                                   
        if self.use_swat:
                                        
                             
            magnitude_ratio = config.get('importance_magnitude_ratio', 0.7)
            gradient_ratio = config.get('importance_gradient_ratio', 0.3)

            output_sparsity_config = {
                'weight_sparsity': 0.0,                   
                'activation_sparsity': 0.0,              
                'method': self.sparsity_method,
                'topk_period': config.get('topk_period', 20),
                'activation_sparsity_mode': 'uniform',                    
                'layer_index': total_fc_layers,         
                'total_layers': total_fc_layers + 1,             
                'layered_threshold_ratio': config.get('layered_threshold_ratio', 0.35),
                'target_activation_sparsity': config.get('mlp_activation_sparsity', 0.4),
                'importance_magnitude_ratio': magnitude_ratio,
                'importance_gradient_ratio': gradient_ratio
            }
            self.affine_output = SparseMLP(in_features=config['layers'][-1], out_features=1,
                                         sparsity_config=output_sparsity_config)
        else:
            self.affine_output = torch.nn.Linear(in_features=config['layers'][-1], out_features=1)
            
        self.logistic = torch.nn.Sigmoid()
        
                   
        if self.use_swat:
                                         
                                   
            explicit_total_rounds = config.get('num_round', None)
            self.progressive_scheduler = SimpleProgressiveScheduler(
                clients_participation_ratio=config.get('clients_sample_ratio', 1.0),
                sparsity_schedule=config.get('sparsity_schedule', 'progressive'),
                target_weight_sparsity=config.get('mlp_weight_sparsity', 0.8),
                target_activation_sparsity=config.get('mlp_activation_sparsity', 0.8),
                warmup_rounds=config.get('warmup_rounds', 20),
                progressive_rounds=config.get('progressive_rounds', 30),
                activation_sparsity_mode=config.get('activation_sparsity_mode', 'uniform'),
                layered_threshold_ratio=config.get('layered_threshold_ratio', 0.35),
                total_rounds=explicit_total_rounds
            )
            self.use_progressive = True
                                               
            if explicit_total_rounds is None:
                config['num_round'] = self.progressive_scheduler.total_rounds
            schedule_type = "Progressive" if config.get('sparsity_schedule', 'progressive') == 'progressive' else "One-shot"
            print(f"[Init] Enabled three-stage {schedule_type} sparsification scheduler, total rounds: {config['num_round']}")
        else:
            self.use_progressive = False

    def forward(self, item_indices):
                           
        device = next(self.parameters()).device
        user_indices = torch.LongTensor([0 for i in range(len(item_indices))]).to(device)
        
                        
        user_embedding = self.embedding_user(user_indices)
        item_embedding = self.embedding_item(item_indices)
        vector = torch.cat([user_embedding, item_embedding], dim=-1)
        
                        
        for idx, _ in enumerate(range(len(self.fc_layers))):
            vector = self.fc_layers[idx](vector)
            vector = torch.nn.ReLU()(vector)
                                                     
                                                      
        
                       
        logits = self.affine_output(vector)
        rating = self.logistic(logits)
        return rating
    
    def update_swat_gradients(self):
        if not self.use_swat:
            return
        
                       
        for fc_layer in self.fc_layers:
            if hasattr(fc_layer, 'update_gradients'):
                fc_layer.update_gradients()
        
                    
        if hasattr(self.affine_output, 'update_gradients'):
            self.affine_output.update_gradients()
    
    def update_mlp_sparsity(self, current_round, performance_feedback=None):
        if not self.use_swat:
            return 0.0
        
        if self.use_progressive and hasattr(self, 'progressive_scheduler'):
                      
            current_sparsity = self.progressive_scheduler.update_model_sparsity(self, current_round)
            return current_sparsity
        
        elif hasattr(self, 'mlp_scheduler'):
                        
            target_sparsity = self.mlp_scheduler.update_model_sparsity(self, current_round)
            return target_sparsity
        
        return 0.0
    
    def get_layer_activation_sparsity(self):
        if not self.use_swat:
            return {}
        
        layer_sparsity = {}
        
                     
        for i, fc_layer in enumerate(self.fc_layers):
            if hasattr(fc_layer, 'get_actual_activation_sparsity'):
                actual_sparsity = fc_layer.get_actual_activation_sparsity()
                layer_sparsity[f'fc_layer_{i}'] = actual_sparsity
            elif hasattr(fc_layer, 'activation_sparsity'):
                layer_sparsity[f'fc_layer_{i}'] = fc_layer.activation_sparsity
            else:
                layer_sparsity[f'fc_layer_{i}'] = 0.0
        
                           
        if hasattr(self.affine_output, 'get_actual_activation_sparsity'):
            output_sparsity = self.affine_output.get_actual_activation_sparsity()
            layer_sparsity['output_layer'] = output_sparsity
        elif hasattr(self.affine_output, 'activation_sparsity'):
            layer_sparsity['output_layer'] = self.affine_output.activation_sparsity
        else:
            layer_sparsity['output_layer'] = 0.0
        
        return layer_sparsity
    
    def get_progressive_phase_info(self, current_round):
        if self.use_progressive and hasattr(self, 'progressive_scheduler'):
            weight_sparsity, activation_sparsity, phase_name =\
                self.progressive_scheduler.get_sparsity(current_round)
            
                          
            layer_activation_sparsity = self.get_layer_activation_sparsity()
            
            return {
                'phase_name': phase_name,
                'weight_sparsity': weight_sparsity,
                'activation_sparsity': activation_sparsity,
                'layer_activation_sparsity': layer_activation_sparsity,
                'round': current_round
            }
        return {}
    
    def get_mlp_sparsity_stats(self):
        if not self.use_swat:
            return {
                'mlp_sparsity': 0.0, 
                'mlp_sparse_params': 0,
                'mlp_total_params': 0,
                'embedding_params': self.embedding_user.weight.numel() + self.embedding_item.weight.numel(),
                'details': {}
            }
        
        return compute_mlp_sparsity_stats(self)
    
    def get_computation_reduction(self):
        if not self.use_swat:
            return 0.0
        
        try:
            input_size = self.latent_dim * 2                         
            flop_reduction, total_flops, sparse_flops = compute_mlp_flop_reduction(
                self, input_size, batch_size=1)
            return flop_reduction
        except:
            return 0.0
    
    def get_communication_impact(self):
        return {
            'embedding_sparsity': 0.0,           
            'communication_reduction': 0.0,         
            'item_embed_params': self.embedding_item.weight.numel(),
            'preserved_communication': True
        }
    
    def print_optimization_summary(self):
        if not self.use_swat:
            print("SWAT sparsification not enabled")
            return
        
        mlp_stats = self.get_mlp_sparsity_stats()
        comp_reduction = self.get_computation_reduction()
        comm_impact = self.get_communication_impact()
        
        print("\n" + "*" * 50)
        print("MLP Layer Computation Optimization Summary")
        print("*" * 50)
        print(f"MLP layer sparsity rate: {mlp_stats.get('mlp_sparsity', 0.0):.1%}")
        print(f"Estimated computation reduction: {comp_reduction:.1%}")
        print(f"Embedding layer parameters: {mlp_stats.get('embedding_params', 0):,} (not sparsified)")
        print(f"MLP layer parameters: {mlp_stats.get('mlp_total_params', 0):,} (sparsified)")
        print(f"Communication protocol: {'Unchanged' if comm_impact['preserved_communication'] else 'Changed'}")
        print("*" * 50)

    def init_weight(self):
        pass


class MLPEngine(Engine):
    def __init__(self, config):
        self.model = MLP(config)
        if config['use_cuda'] is True:
            use_cuda(True, config['device_id'])
            self.model.cuda()
        super(MLPEngine, self).__init__(config)
        print(self.model)
