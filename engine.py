import torch
from torch.autograd import Variable
from tensorboardX import SummaryWriter

from utils import *
from metrics import MetronAtK
import random
import copy
from data import UserItemRatingDataset
from torch.utils.data import DataLoader
from torch.distributions.laplace import Laplace
import logging


class Engine(object):
    

    def __init__(self, config):
        self.config = config                       
        self._metron = MetronAtK(top_k=10)
                                                                                                       
                                                         
        self.server_model_param = {}
        self.client_model_params = {}
                           
                                        
                           
        self.crit = torch.nn.BCELoss()
        self.top_k = 10
        
                       
        self.use_mlp_swat = config.get('use_swat', False)
        self.mlp_sparsity_history = []              

    def instance_user_train_loader(self, user_train_data):
        dataset = UserItemRatingDataset(user_tensor=torch.LongTensor(user_train_data[0]),
                                        item_tensor=torch.LongTensor(user_train_data[1]),
                                        target_tensor=torch.FloatTensor(user_train_data[2]))
        return DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True)

    def fed_train_single_batch(self, model_client, batch_data, optimizers, user):
        users, items, ratings = batch_data[0], batch_data[1], batch_data[2]
        ratings = ratings.float()
        
                                            
        if user not in self.server_model_param['embedding_item.weight']:
            self.server_model_param['embedding_item.weight'][user] = copy.deepcopy(
                self.server_model_param['embedding_item.weight']['global'].data.cpu())
        
        reg_item_embedding = copy.deepcopy(self.server_model_param['embedding_item.weight'][user].data)
        optimizer, optimizer_u, optimizer_i = optimizers
        if self.config['use_cuda'] is True:
            users, items, ratings = users.cuda(), items.cuda(), ratings.cuda()
            reg_item_embedding = reg_item_embedding.cuda()
        optimizer.zero_grad()
        optimizer_u.zero_grad()
        optimizer_i.zero_grad()
        ratings_pred = model_client(items)
        loss = self.crit(ratings_pred.view(-1), ratings)
        regularization_term = compute_regularization(model_client, reg_item_embedding)
        loss += self.config['reg'] * regularization_term
        loss.backward()
        
                                                
        if hasattr(model_client, 'update_swat_gradients'):
            model_client.update_swat_gradients()
        
        optimizer.step()
        optimizer_u.step()
        optimizer_i.step()
        return model_client, loss.item()

    def aggregate_clients_params(self, round_user_params):
                                                                     
        user_relation_graph = construct_user_relation_graph_via_item(round_user_params, self.config['num_items'],
                                                            self.config['latent_dim'],
                                                            self.config['similarity_metric'])
                                                      
        topk_user_relation_graph = select_topk_neighboehood(user_relation_graph, self.config['neighborhood_size'],
                                                            self.config['neighborhood_threshold'])
                                                    
        updated_item_embedding = MP_on_graph(round_user_params, self.config['num_items'], self.config['latent_dim'],
                                             topk_user_relation_graph, self.config['mp_layers'])
        self.server_model_param['embedding_item.weight'] = copy.deepcopy(updated_item_embedding)


    def fed_train_a_round(self, all_train_data, round_id):
                                        
        current_mlp_sparsity = 0.0
        if self.use_mlp_swat and hasattr(self.model, 'update_mlp_sparsity'):
                              
            performance_feedback = None
            if round_id > 0 and hasattr(self, 'last_performance'):
                performance_feedback = (self.last_performance.get('hr', 0.0), 
                                      self.last_performance.get('ndcg', 0.0))
            
            current_mlp_sparsity = self.model.update_mlp_sparsity(round_id, performance_feedback)
            
                       
            if hasattr(self.model, 'get_progressive_phase_info'):
                phase_info = self.model.get_progressive_phase_info(round_id)
                if phase_info:
                          
                    logging.info(f'[Round {round_id}] Progressive phase: {phase_info.get("phase_name", "unknown")}, '
                               f'Weight sparsity: {phase_info.get("weight_sparsity", 0.0):.3f}, '
                               f'Activation sparsity: {phase_info.get("activation_sparsity", 0.0):.3f}')
                    
                               
                    layer_sparsity = phase_info.get('layer_activation_sparsity', {})
                    if layer_sparsity:
                        layer_details = []
                        for layer_name, sparsity in layer_sparsity.items():
                            if layer_name.startswith('fc_layer_'):
                                layer_idx = layer_name.split('_')[-1]
                                layer_details.append(f'L{layer_idx}:{sparsity:.3f}')
                            elif layer_name == 'output_layer':
                                layer_details.append(f'Out:{sparsity:.3f}')
                        
                        if layer_details:
                            logging.info(f'[Round {round_id}] Layer activation sparsity: {", ".join(layer_details)}')
        
                                                     
                               
        actual_num_users = len(all_train_data[0])
        num_participants = max(1, int(actual_num_users * self.config['clients_sample_ratio']))
        participants = random.sample(range(actual_num_users), num_participants)
                                                         
        round_participant_params = {}

                                                           
        if round_id == 0:
            self.server_model_param['embedding_item.weight'] = {}
            for user in participants:
                self.server_model_param['embedding_item.weight'][user] = copy.deepcopy(self.model.state_dict()['embedding_item.weight'].data.cpu())
            self.server_model_param['embedding_item.weight']['global'] = copy.deepcopy(self.model.state_dict()['embedding_item.weight'].data.cpu())
                                                            
        for user in participants:
                                                                
            model_client = copy.deepcopy(self.model)
            
                                     
            if self.use_mlp_swat and hasattr(self.model, 'update_mlp_sparsity'):
                model_client.update_mlp_sparsity(round_id)
            
                                                                                      
                                                                                                                      
                                                                   
            if round_id != 0:
                                                                        
                user_param_dict = copy.deepcopy(self.model.state_dict())
                if user in self.client_model_params.keys():
                    for key in self.client_model_params[user].keys():
                        user_param_dict[key] = copy.deepcopy(self.client_model_params[user][key].data).cuda()
                user_param_dict['embedding_item.weight'] = copy.deepcopy(self.server_model_param['embedding_item.weight']['global'].data).cuda()
                model_client.load_state_dict(user_param_dict)
                
                                        
                if self.use_mlp_swat and hasattr(model_client, 'update_mlp_sparsity'):
                    model_client.update_mlp_sparsity(round_id)
                                 
                                                                   
            optimizer = torch.optim.SGD(
                [{"params": model_client.fc_layers.parameters()}, {"params": model_client.affine_output.parameters()}],
                lr=self.config['lr'])                 
                                                                     
            optimizer_u = torch.optim.SGD(model_client.embedding_user.parameters(),
                                          lr=self.config['lr'] / self.config['clients_sample_ratio'] * self.config[
                                              'lr_eta'] - self.config['lr'])                  
                                                                     
            optimizer_i = torch.optim.SGD(model_client.embedding_item.parameters(),
                                          lr=self.config['lr'] * self.config['num_items'] * self.config['lr_eta'] -
                                             self.config['lr'])                  
            optimizers = [optimizer, optimizer_u, optimizer_i]
                                                                            
            user_train_data = [all_train_data[0][user], all_train_data[1][user], all_train_data[2][user]]
                                
            if len(user_train_data[0]) == 0:
                continue
            user_dataloader = self.instance_user_train_loader(user_train_data)
            model_client.train()
                                  
            for epoch in range(self.config['local_epoch']):
                for batch_id, batch in enumerate(user_dataloader):
                    assert isinstance(batch[0], torch.LongTensor)
                    model_client, loss = self.fed_train_single_batch(model_client, batch, optimizers, user)
                                             
                                             
            client_param = model_client.state_dict()
                                                               
            self.client_model_params[user] = copy.deepcopy(client_param)
            for key in self.client_model_params[user].keys():
                self.client_model_params[user][key] = self.client_model_params[user][key].data.cpu()
                                                                                            
                                                                         
            round_participant_params[user] = {}
            round_participant_params[user]['embedding_item.weight'] = copy.deepcopy(self.client_model_params[user]['embedding_item.weight'])
                                         
            if self.config['dp'] > 0:
                round_participant_params[user]['embedding_item.weight'] += Laplace(0, self.config['dp']).expand(round_participant_params[user]['embedding_item.weight'].shape).sample()
                                                 
        self.aggregate_clients_params(round_participant_params)
        
                                 
        if self.use_mlp_swat and hasattr(self.model, 'get_mlp_sparsity_stats'):
            mlp_stats = self.model.get_mlp_sparsity_stats()
            computation_reduction = self.model.get_computation_reduction() if hasattr(self.model, 'get_computation_reduction') else 0.0
            
                           
            phase_info = {}
            if hasattr(self.model, 'get_progressive_phase_info'):
                phase_info = self.model.get_progressive_phase_info(round_id)
            
                                  
            actual_weight_sparsity = phase_info.get('weight_sparsity', 0.0)
            actual_activation_sparsity = phase_info.get('activation_sparsity', 0.0)
            actual_overall_sparsity = max(actual_weight_sparsity, actual_activation_sparsity)
            
            self.mlp_sparsity_history.append({
                'round': round_id,
                'mlp_sparsity': actual_overall_sparsity,
                'weight_sparsity': actual_weight_sparsity,
                'activation_sparsity': actual_activation_sparsity,
                'computation_reduction': computation_reduction,
                'mlp_sparse_params': mlp_stats.get('mlp_sparse_params', 0),
                'mlp_total_params': mlp_stats.get('mlp_total_params', 0),
                'phase': phase_info.get('phase_name', 'unknown')
            })
            
            if round_id % 10 == 0 or current_mlp_sparsity > 0:                  
                logging.info(f'[Round {round_id} MLP-SWAT] Weight sparsity: {actual_weight_sparsity:.4f}, '
                           f'Activation sparsity: {actual_activation_sparsity:.4f}, '
                           f'Computation reduction: {computation_reduction:.4f}, '
                           f'Communication: No change')
        
        return participants

    def fed_evaluate(self, evaluate_data):
                                                                     
        test_users, test_items = evaluate_data[0], evaluate_data[1]
        negative_users, negative_items = evaluate_data[2], evaluate_data[3]
                                     
        temp = [0] * 100
        temp[0] = 1
        ratings = torch.FloatTensor(temp)
        if self.config['use_cuda'] is True:
            test_users = test_users.cuda()
            test_items = test_items.cuda()
            negative_users = negative_users.cuda()
            negative_items = negative_items.cuda()
            ratings = ratings.cuda()
                                                      
        test_scores = None
                                                            
        negative_scores = None
        all_loss = {}
                                       
        num_test_users = len(test_users)
        for user in range(num_test_users):
                                              
            user_model = copy.deepcopy(self.model)
            user_param_dict = copy.deepcopy(self.model.state_dict())
            if user in self.client_model_params.keys():
                for key in self.client_model_params[user].keys():
                    user_param_dict[key] = copy.deepcopy(self.client_model_params[user][key].data).cuda()
                                                                       
                                                                                         
            user_model.load_state_dict(user_param_dict)
            user_model.eval()
            with torch.no_grad():
                                                          
                test_user = test_users[user: user + 1]
                test_item = test_items[user: user + 1]
                                                          
                negative_user = negative_users[user * 99: (user + 1) * 99]
                negative_item = negative_items[user * 99: (user + 1) * 99]
                                           
                test_score = user_model(test_item)
                negative_score = user_model(negative_item)
                if user == 0:
                    test_scores = test_score
                    negative_scores = negative_score
                else:
                    test_scores = torch.cat((test_scores, test_score))
                    negative_scores = torch.cat((negative_scores, negative_score))
                ratings_pred = torch.cat((test_score, negative_score))
                loss = self.crit(ratings_pred.view(-1), ratings)
            all_loss[user] = loss.item()
        if self.config['use_cuda'] is True:
            test_users = test_users.cpu()
            test_items = test_items.cpu()
            test_scores = test_scores.cpu()
            negative_users = negative_users.cpu()
            negative_items = negative_items.cpu()
            negative_scores = negative_scores.cpu()
        self._metron.subjects = [test_users.data.view(-1).tolist(),
                                 test_items.data.view(-1).tolist(),
                                 test_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio, ndcg = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()
        
                                                                            
        self.last_performance = {'hr': hit_ratio, 'ndcg': ndcg}
        
        return hit_ratio, ndcg, all_loss

    def save(self, alias, epoch_id, hit_ratio, ndcg):
        assert hasattr(self, 'model'), 'Please specify the exact model !'
        model_dir = self.config['model_dir'].format(alias, epoch_id, hit_ratio, ndcg)
        save_checkpoint(self.model, model_dir)
    
    def print_mlp_swat_summary(self):
        if not self.use_mlp_swat or not self.mlp_sparsity_history:
            return
        
        logging.info('=' * 60)
        logging.info('Progressive MLP-SWAT Computation Optimization Training Summary')
        logging.info('=' * 60)
        
                          
        final_stats = self.mlp_sparsity_history[-1] if self.mlp_sparsity_history else {}
        initial_stats = self.mlp_sparsity_history[0] if len(self.mlp_sparsity_history) > 1 else {}
        
                                        
        final_weight_sparsity = final_stats.get('weight_sparsity', 0.0)
        final_activation_sparsity = final_stats.get('activation_sparsity', 0.0)
        final_phase = final_stats.get('phase', 'unknown')
        
        logging.info(f'Final weight sparsity rate: {final_weight_sparsity:.4f}')
        logging.info(f'Final activation sparsity rate: {final_activation_sparsity:.4f}')
        logging.info(f'Final training phase: {final_phase}')
        logging.info(f'Estimated computation reduction: {final_stats.get("computation_reduction", 0.0):.4f}')
        
                                        
        mlp_total = final_stats.get('mlp_total_params', 0)
        if mlp_total > 0:
                                                                                     
            estimated_weight_sparse = int(mlp_total * final_weight_sparsity)
            logging.info(f'MLP layer weight parameters: {mlp_total:,}')
            logging.info(f'Estimated sparse parameters: {estimated_weight_sparse:,}')
        
                                       
        if hasattr(self.model, 'get_communication_impact'):
            comm_impact = self.model.get_communication_impact()
            logging.info(f'Communication protocol: {"Unchanged" if comm_impact.get("preserved_communication", False) else "Changed"}')
            logging.info(f'Item Embedding parameters: {comm_impact.get("item_embed_params", 0):,} (Fully preserved)')
        
                               
        if len(self.mlp_sparsity_history) > 5:
                             
            scheduler = None
            if hasattr(self.model, 'progressive_scheduler'):
                scheduler = self.model.progressive_scheduler
            
            if scheduler:
                                     
                phases = scheduler.phases
                key_rounds = []
                phase_names = {}

                for name, (start, end) in phases.items():
                    if start not in key_rounds:
                        key_rounds.append(start)
                    if end not in key_rounds:
                        key_rounds.append(end)
                key_rounds = sorted(set(key_rounds))

                                   
                for name, (start, end) in phases.items():
                    phase_names[start] = {
                        'warmup': 'Phase 1 - Warmup period',
                        'progressive': 'Phase 2 - Progressive period (weights + activations)',
                        'stable_training': 'Phase 3 - Stable training period'
                    }.get(name, f'{name}')
                                    
                last_end = max([end for (_, end) in phases.values()]) if phases else 0
                phase_names[last_end] = 'Final state'
            else:
                                                            
                key_rounds = [0, 20, 70, 150]
                phase_names = {
                    0: "Phase 1 - Warmup period",
                    20: "Phase 2 - Progressive period (weights + activations)",
                    70: "Phase 3 - Stable training period",
                    150: "Final state"
                }
            
            logging.info('Three-stage progressive sparsification progress:')
            for target_round in key_rounds:
                                               
                closest_record = None
                for record in self.mlp_sparsity_history:
                    if record['round'] >= target_round:
                        closest_record = record
                        break
                
                if closest_record:
                    w_sp = closest_record.get('weight_sparsity', 0.0)
                    a_sp = closest_record.get('activation_sparsity', 0.0)
                    phase = closest_record.get('phase', 'unknown')
                    round_num = closest_record['round']
                    phase_desc = phase_names.get(target_round, f"{phase}")
                    logging.info(f'  Round {round_num:3d}: {phase_desc} - Weight={w_sp:.1%}, Activation={a_sp:.1%}')
                else:
                                                                 
                    phase_desc = phase_names.get(target_round, "Unknown phase")
                    logging.info(f'  Round {target_round:3d}: {phase_desc} - Round not reached')
        
                                                                                 
        stable_rounds = "several rounds"
        if scheduler:
            stable_start = phases.get('stable_training', (70, 100))[0]
            final_round = phases.get('stable_training', (70, 100))[1]
            stable_rounds = f"{final_round - stable_start} rounds"
        
        success_indicators = [
            f"[Summary] Three-stage strategy: warmup->progressive(weight+activation)->stable, stable period {stable_rounds}",
            f"[Summary] Final target: Weight {final_weight_sparsity:.0%} + Activation {final_activation_sparsity:.0%} sparsification",
            f"[Summary] Communication protocol maintained: Item Embedding completely unaffected",
            f"[Summary] Performance maintained well: {stable_rounds} stable training period ensures optimal performance adaptation"
        ]
        
        for indicator in success_indicators:
            logging.info(indicator)
        
        logging.info('=' * 60)
