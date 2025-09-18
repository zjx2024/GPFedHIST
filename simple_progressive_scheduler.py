import math
import logging


class SimpleProgressiveScheduler:
    
    def __init__(self, clients_participation_ratio=1.0, sparsity_schedule='progressive', 
                 target_weight_sparsity=0.8, target_activation_sparsity=0.8,
                 warmup_rounds=20, progressive_rounds=30, activation_sparsity_mode='uniform',
                 layered_threshold_ratio=0.35, total_rounds=None):
        self.clients_participation_ratio = clients_participation_ratio
        self.sparsity_schedule = sparsity_schedule                              
        self.target_weight_sparsity = target_weight_sparsity
        self.target_activation_sparsity = target_activation_sparsity
        self.warmup_rounds = warmup_rounds
        self.progressive_rounds = progressive_rounds
        self.activation_sparsity_mode = activation_sparsity_mode
        self.layered_threshold_ratio = layered_threshold_ratio
        
                                          
                                              
        if total_rounds is not None and total_rounds > 0:
            self.total_rounds = int(total_rounds)
        else:
            if clients_participation_ratio == 1.0:
                self.total_rounds = 150
            elif clients_participation_ratio == 0.1:
                self.total_rounds = 600
            else:
                               
                self.total_rounds = 150

                                                       
        progressive_start = max(0, int(self.warmup_rounds))
        progressive_end = min(self.total_rounds, progressive_start + int(self.progressive_rounds))
                                                            
        self.phases = {
            'warmup': (0, min(self.total_rounds, int(self.warmup_rounds))),
            'progressive': (progressive_start, progressive_end),
            'stable_training': (progressive_end, self.total_rounds)
        }
            
        self.current_weight_sparsity = 0.0
        self.current_activation_sparsity = 0.0
        
        schedule_desc = "Progressive" if sparsity_schedule == 'progressive' else "One-shot"
        print(f"[Init] Three-stage {schedule_desc} sparsification scheduler initialized")
        print(f"[Init] Client participation: {clients_participation_ratio:.1%}, Total rounds: {self.total_rounds}, Schedule strategy: {schedule_desc}")
        print(f"[Init] Target sparsity: Weight={self.target_weight_sparsity:.0%}, Activation={self.target_activation_sparsity:.0%}")
        print(f"[Init] Phase configuration: Warmup={self.warmup_rounds} rounds, Progressive={self.progressive_rounds} rounds")
        self._print_schedule()
    
    def _print_schedule(self):
        print("[Plan] Progressive sparsification plan:")
        if self.sparsity_schedule == 'one_shot':
            phase_descriptions = {
                'warmup': 'Warmup period - No sparsification',
                'progressive': 'One-shot period - Directly jump to final sparsity',
                'stable_training': 'Stable training period - Maintain final sparsity',
                'target': 'Target sparsification period'
            }
        else:
            phase_descriptions = {
                'warmup': 'Warmup period - No sparsification',
                'progressive': 'Progressive period - Weights and activations rise to target',
                'stable_training': 'Stable training period - Maintain final sparsity',
                'target': 'Target sparsification period'
            }
        
        for phase_name, (start, end) in self.phases.items():
            desc = phase_descriptions.get(phase_name, 'Sparsification phase')
            print(f"  Round {start:2d}-{end:2d}: {desc}")
    
    def get_sparsity(self, current_round):
        
                
        current_phase = self._get_current_phase(current_round)
        
        if current_phase == 'warmup':
                        
            weight_sparsity = 0.0
            activation_sparsity = 0.0
        
        elif current_phase == 'progressive':
            if self.sparsity_schedule == 'one_shot':
                                            
                weight_sparsity = self.target_weight_sparsity
                activation_sparsity = self.target_activation_sparsity
            else:
                                        
                start_round, end_round = self.phases['progressive']
                progress = (current_round - start_round) / (end_round - start_round)
                progress = max(0.0, min(1.0, progress))

                weight_sparsity = progress * self.target_weight_sparsity
                activation_sparsity = progress * self.target_activation_sparsity
        
        elif current_phase == 'stable_training':
                           
            weight_sparsity = self.target_weight_sparsity           
            activation_sparsity = self.target_activation_sparsity       
        
        else:
                         
            weight_sparsity = self.target_weight_sparsity
            activation_sparsity = self.target_activation_sparsity
        
                
        self.current_weight_sparsity = weight_sparsity
        self.current_activation_sparsity = activation_sparsity
        
        return weight_sparsity, activation_sparsity, current_phase
    
    def _get_current_phase(self, current_round):
        for phase_name, (start, end) in self.phases.items():
            if start <= current_round < end:
                return phase_name
        return 'target'           
    
    def update_model_sparsity(self, model, current_round):
        weight_sparsity, activation_sparsity, phase = self.get_sparsity(current_round)
        
                           
        fc_layers = [m for m in model.modules() if hasattr(m, 'update_weight_mask')]
        total_fc_layers = len(fc_layers)
        
                    
        layer_index = 0
        for module in model.modules():
            if hasattr(module, 'sparsity_config'):
                module.sparsity_config['weight_sparsity'] = weight_sparsity
                module.sparsity_config['activation_sparsity'] = activation_sparsity
                             
                if hasattr(module, 'sparsity_phase'):
                    module.sparsity_phase = phase
                if hasattr(module, 'topk_period'):
                    module.topk_period = int(getattr(module, 'topk_period', 20))
                
                            
                if hasattr(module, 'update_weight_mask'):
                    module.update_weight_mask(weight_sparsity)
                
                               
                if hasattr(module, 'update_activation_sparsity'):
                    module.update_activation_sparsity(activation_sparsity)
                    module.activation_sparsity_mode = self.activation_sparsity_mode
                              
                    module.layered_threshold_ratio = self.layered_threshold_ratio
                    module.target_activation_sparsity = self.target_activation_sparsity
                                     
                    module.update_layer_info(layer_index, total_fc_layers)
                    layer_index += 1
                elif hasattr(module, 'activation_sparsity'):
                                                         
                    module.activation_sparsity = activation_sparsity
        
                                             
        key_rounds = [0, 10, 20, 25, 30, 40, 50, 55, 60, 70, 75, 80, 90, 100]
        if current_round in key_rounds or current_round % 10 == 0:
                                  
            if not hasattr(self, '_logged_rounds'):
                self._logged_rounds = set()
            if current_round not in self._logged_rounds:
                logging.info(f'[Round {current_round}] Progressive Sparsity - Phase: {phase}, '
                           f'Weight: {weight_sparsity:.3f}, Activation: {activation_sparsity:.3f}')
                
                             
                self._log_layer_activation_sparsity(model, current_round)
                
                self._logged_rounds.add(current_round)
        
        return max(weight_sparsity, activation_sparsity)
    
    def _log_layer_activation_sparsity(self, model, current_round):
        if hasattr(model, 'get_layer_activation_sparsity'):
            layer_sparsity = model.get_layer_activation_sparsity()
            if layer_sparsity:
                layer_details = []
                for layer_name, sparsity in layer_sparsity.items():
                    if layer_name.startswith('fc_layer_'):
                        layer_idx = layer_name.split('_')[-1]
                        layer_details.append(f'L{layer_idx}:{sparsity:.3f}')
                    elif layer_name == 'output_layer':
                        layer_details.append(f'Out:{sparsity:.3f}')
                
                if layer_details:
                                 
                    sparsity_values = [sparsity for sparsity in layer_sparsity.values() if 'fc_layer_' in str(layer_sparsity)]
                    fc_sparsity_values = [layer_sparsity[k] for k in layer_sparsity.keys() if k.startswith('fc_layer_')]
                    
                    if len(set([round(s, 3) for s in fc_sparsity_values])) > 1:
                        mode_info = "(layered mode)"
                    else:
                        mode_info = "(uniform mode)"
                    
                    logging.info(f'[Round {current_round}] Activation sparsity layers: {", ".join(layer_details)} {mode_info}')
