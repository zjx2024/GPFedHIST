import pandas as pd
import numpy as np
import datetime
import os
import argparse
from mlp import MLPEngine
from data import SampleGenerator
from utils import *


                   
parser = argparse.ArgumentParser()
parser.add_argument('--alias', type=str, default='fedgraph')
parser.add_argument('--clients_sample_ratio', type=float, default=1.0)
parser.add_argument('--clients_sample_num', type=int, default=0)
parser.add_argument('--num_round', type=int, default=150)
                                                                                               
parser.add_argument('--local_epoch', type=int, default=1)
parser.add_argument('--neighborhood_size', type=int, default=0)
parser.add_argument('--neighborhood_threshold', type=float, default=1.)
parser.add_argument('--mp_layers', type=int, default=1)
parser.add_argument('--similarity_metric', type=str, default='cosine')
parser.add_argument('--reg', type=float, default=1.0)
parser.add_argument('--lr_eta', type=int, default=80)
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--optimizer', type=str, default='sgd')
parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--dataset', type=str, default='100k')
parser.add_argument('--num_users', type=int)
parser.add_argument('--num_items', type=int)
parser.add_argument('--latent_dim', type=int, default=32)
parser.add_argument('--num_negative', type=int, default=4)
parser.add_argument('--layers', type=str, default='64, 32, 16, 8')
parser.add_argument('--l2_regularization', type=float, default=0.)
parser.add_argument('--dp', type=float, default=0.)
parser.add_argument('--use_cuda', type=bool, default=True)
parser.add_argument('--device_id', type=int, default=0)
parser.add_argument('--model_dir', type=str, default='checkpoints/{}_Epoch{}_HR{:.4f}_NDCG{:.4f}.model')

              
parser.add_argument('--use_swat', type=bool, default=True, help='Enable MLP layer SWAT sparse training')
parser.add_argument('--mlp_weight_sparsity', type=float, default=0.7, help='MLP layer weight final target sparsity rate (default 0.7)')
parser.add_argument('--mlp_activation_sparsity', type=float, default=0.4, help='MLP layer activation final target sparsity rate (default 0.4)')
parser.add_argument('--sparsity_method', type=str, default='magnitude_gradient',
                   choices=['constant', 'erdos_renyi', 'magnitude', 'magnitude_gradient'], 
                   help='Weight sparsity method: constant(uniform random), erdos_renyi(ER kernel sparse), magnitude(based on weight magnitude, SWAT default), magnitude_gradient(combined magnitude and gradient importance)')
parser.add_argument('--sparsity_schedule', type=str, default='progressive',
                   choices=['progressive', 'one_shot'], help='Sparsity scheduling strategy: progressive(gradual) or one_shot(directly jump to final sparsity after warmup)')
parser.add_argument('--activation_sparsity_mode', type=str, default='uniform',
                   choices=['uniform', 'layered'], help='Activation sparsity mode: uniform(all layers same sparsity) or layered(different layers different sparsity based on average)')
parser.add_argument('--layered_threshold_ratio', type=float, default=0.35, help='Threshold ratio for layered activation sparsity (default 0.35, means layered mode starts when sparsity > 35% of target)')
parser.add_argument('--warmup_rounds', type=int, default=20, help='Warmup rounds (default 20 rounds)')
                                                                                                                          
parser.add_argument('--progressive_rounds', type=int, default=50, help='Progressive rounds (default 50 rounds, starting after warmup ends)')
                                                                                                                                                                
parser.add_argument('--topk_period', type=int, default=10, help='Top-K threshold update period for SWAT (default 20 batches/steps)')
parser.add_argument('--importance_magnitude_ratio', type=float, default=0.3, help='Importance weighting: magnitude ratio (default 0.3)')
parser.add_argument('--importance_gradient_ratio', type=float, default=0.7, help='Importance weighting: gradient ratio (default 0.7)')

                                          

args = parser.parse_args()

        
config = vars(args)
if len(config['layers']) > 1:
    config['layers'] = [int(item) for item in config['layers'].split(',')]
else:
    config['layers'] = int(config['layers'])
if config['dataset'] == 'ml-1m':
    config['num_users'] = 6040
    config['num_items'] = 3706
elif config['dataset'] == '100k':
    config['num_users'] = 943
    config['num_items'] = 1682
elif config['dataset'] == 'lastfm-2k':
    config['num_users'] = 1892
    config['num_items'] = 17632
elif config['dataset'] == 'hetrec2011-ml-2k':
    config['num_users'] = 2113
    config['num_items'] = 10109
else:
    pass
engine = MLPEngine(config)

          
path = 'log/'
          
os.makedirs(path, exist_ok=True)
                           
current_time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
swat_status = "swat" if config['use_swat'] else "baseline"
dataset_name = config['dataset']           
participation = f"p{int(config['clients_sample_ratio'] * 100)}"                          
rounds = f"r{config['num_round']}"

                   
if config['use_swat']:
    schedule_type = config.get('sparsity_schedule', 'progressive')
    weight_sparsity = int(config.get('mlp_weight_sparsity', 0.6) * 100)
    activation_sparsity = int(config.get('mlp_activation_sparsity', 0.4) * 100)
    warmup_rounds = config.get('warmup_rounds', 20)
    progressive_rounds = config.get('progressive_rounds', 30)
    mag_ratio = config.get('importance_magnitude_ratio', 0.7)
    grad_ratio = config.get('importance_gradient_ratio', 0.3)
    mag_ratio_pct = int(mag_ratio * 100)
    grad_ratio_pct = int(grad_ratio * 100)
    
                 
    if schedule_type == 'progressive':
        schedule_short = 'prog'
    elif schedule_type == 'one_shot':
        schedule_short = 'shot'
    else:
        schedule_short = schedule_type
    
    sparsity_info = f"{schedule_short}_w{weight_sparsity}_a{activation_sparsity}_wu{warmup_rounds}_pr{progressive_rounds}_im{mag_ratio_pct}_ig{grad_ratio_pct}"
    filename = f"{swat_status}_{dataset_name}_d{config['latent_dim']}_{sparsity_info}_{participation}_{rounds}_{current_time}.txt"
else:
    filename = f"{swat_status}_{dataset_name}_d{config['latent_dim']}_{participation}_{rounds}_{current_time}.txt"
logname = os.path.join(path, filename)
initLogging(logname)

print(f"[Log] Log file: {filename}")
print(f"[Log] SWAT status: {swat_status}")
print(f"[Log] Client participation: {config['clients_sample_ratio']}")
print(f"[Log] Total rounds: {config['num_round']}")
print(f"[Log] Full path: {logname}")
if config.get('use_swat', False):
    print(f"[Log] Importance weighting: magnitude_ratio={config.get('importance_magnitude_ratio', 0.7):.3f}, gradient_ratio={config.get('importance_gradient_ratio', 0.3):.3f}")

                                      
try:
    if config.get('use_swat', False):
        logging.info('=' * 80)
        logging.info('Importance weighting configuration')
        logging.info(f"  magnitude_ratio={config.get('importance_magnitude_ratio', 0.7):.3f}")
        logging.info(f"  gradient_ratio={config.get('importance_gradient_ratio', 0.3):.3f}")
        logging.info('=' * 80)
    if config.get('use_swat', False) and hasattr(engine, 'model') and hasattr(engine.model, 'progressive_scheduler'):
        scheduler = engine.model.progressive_scheduler
        logging.info('=' * 80)
        logging.info('Three-stage Progressive Sparsification Plan (from scheduler)')
        logging.info('- Phase definitions determine target and progression speed for weights/activations')
                            
        phase_desc = {
            'warmup': 'Warmup period - No sparsification',
            'progressive': 'Progressive period - Weights and activations rise to target simultaneously',
            'stable_training': 'Stable training period - Maintain final sparsity rates'
        }
        for name, (start, end) in scheduler.phases.items():
            desc = phase_desc.get(name, name)
            logging.info(f"  Phase: {name:>16s} | Round {start:3d}-{end:3d} | {desc}")
        logging.info(f"  Target sparsity: Weight={scheduler.target_weight_sparsity:.0%}, Activation={scheduler.target_activation_sparsity:.0%}")
        logging.info('=' * 80)
except Exception as e:
    logging.warning(f"Failed to output progressive plan: {e}")

           
dataset_dir = "data/" + config['dataset'] + "/" + "ratings.dat"
if config['dataset'] == "ml-1m":
    rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
elif config['dataset'] == "100k":
    rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
elif config['dataset'] == "lastfm-2k":
    rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
elif config['dataset'] == "hetrec2011-ml-2k":
    rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
else:
    pass
         
user_id = rating[['uid']].drop_duplicates().reindex()
user_id['userId'] = np.arange(len(user_id))
rating = pd.merge(rating, user_id, on=['uid'], how='left')
item_id = rating[['mid']].drop_duplicates()
item_id['itemId'] = np.arange(len(item_id))
rating = pd.merge(rating, item_id, on=['mid'], how='left')
rating = rating[['userId', 'itemId', 'rating', 'timestamp']]
logging.info('Range of userId is [{}, {}]'.format(rating.userId.min(), rating.userId.max()))
logging.info('Range of itemId is [{}, {}]'.format(rating.itemId.min(), rating.itemId.max()))

                         
sample_generator = SampleGenerator(ratings=rating)
validate_data = sample_generator.validate_data
test_data = sample_generator.test_data

hit_ratio_list = []
ndcg_list = []
val_hr_list = []
val_ndcg_list = []
train_loss_list = []
test_loss_list = []
val_loss_list = []
best_val_hr = 0
final_test_round = 0
for round in range(config['num_round']):
           
    logging.info('-' * 80)
    logging.info('Round {} starts !'.format(round))

    all_train_data = sample_generator.store_all_train_data(config['num_negative'])
    logging.info('-' * 80)
    logging.info('Training phase!')
    tr_loss = engine.fed_train_a_round(all_train_data, round_id=round)
           
    train_loss_list.append(tr_loss)

    logging.info('-' * 80)
    logging.info('Testing phase!')
    hit_ratio, ndcg, te_loss = engine.fed_evaluate(test_data)
    test_loss_list.append(te_loss)
           
    logging.info('[Testing Epoch {}] HR = {:.4f}, NDCG = {:.4f}'.format(round, hit_ratio, ndcg))
    hit_ratio_list.append(hit_ratio)
    ndcg_list.append(ndcg)

    logging.info('-' * 80)
    logging.info('Validating phase!')
    val_hit_ratio, val_ndcg, v_loss = engine.fed_evaluate(validate_data)
    val_loss_list.append(v_loss)
    logging.info(
        '[Evluating Epoch {}] HR = {:.4f}, NDCG = {:.4f}'.format(round, val_hit_ratio, val_ndcg))
    val_hr_list.append(val_hit_ratio)
    val_ndcg_list.append(val_ndcg)

    if val_hit_ratio >= best_val_hr:
        best_val_hr = val_hit_ratio
        final_test_round = round

current_time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
result_str = current_time + '-' + 'layers: ' + str(config['layers']) + '-' + 'lr: ' + str(config['lr']) + '-' +\
      'clients_sample_ratio: ' + str(config['clients_sample_ratio']) + '-' + 'num_round: ' + str(config['num_round'])\
      + '-' 'neighborhood_size: ' + str(config['neighborhood_size']) + '-' + 'mp_layers: ' + str(config['mp_layers'])\
      + '-' + 'negatives: ' + str(config['num_negative']) + '-' + 'lr_eta: ' + str(config['lr_eta']) + '-' +\
      'batch_size: ' + str(config['batch_size']) + '-' + 'hr: ' + str(hit_ratio_list[final_test_round]) + '-'\
      + 'ndcg: ' + str(ndcg_list[final_test_round]) + '-' + 'best_round: ' + str(final_test_round) + '-' +\
      'similarity_metric: ' + str(config['similarity_metric']) + '-' + 'neighborhood_threshold: ' +\
      str(config['neighborhood_threshold']) + '-' + 'reg: ' + str(config['reg'])

               
if config.get('use_swat', False):
    result_str += '-' + 'mlp_swat: True' + '-' + 'mlp_weight_sparsity: ' + str(config.get('mlp_weight_sparsity', 0.0)) +\
           '-' + 'mlp_activation_sparsity: ' + str(config.get('mlp_activation_sparsity', 0.0))

          
result_dir = "sh_result/"
os.makedirs(result_dir, exist_ok=True)
file_name = result_dir + '-' + config['dataset'] + ".txt"
with open(file_name, 'a') as file:
    file.write(result_str + '\n')

logging.info('fedgraph')
logging.info('clients_sample_ratio: {}, lr_eta: {}, bz: {}, lr: {}, dataset: {}, layers: {}, negatives: {}, '
             'neighborhood_size: {}, neighborhood_threshold: {}, mp_layers: {}, similarity_metric: {}'.
             format(config['clients_sample_ratio'], config['lr_eta'], config['batch_size'], config['lr'],
                    config['dataset'], config['layers'], config['num_negative'], config['neighborhood_size'],
                    config['neighborhood_threshold'], config['mp_layers'], config['similarity_metric']))

logging.info('hit_list: {}'.format(hit_ratio_list))
logging.info('ndcg_list: {}'.format(ndcg_list))
logging.info('Best test hr: {}, ndcg: {} at round {}'.format(hit_ratio_list[final_test_round],
                                                             ndcg_list[final_test_round],
                                                             final_test_round))

                    
if config.get('use_swat', False):
    engine.print_mlp_swat_summary()
