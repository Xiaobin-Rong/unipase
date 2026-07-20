import torch
from omegaconf import OmegaConf


cfg_path = "/data/hdd0/xiaobin.rong/experiments/study_lm/exp_UniPASE/exp_postnet_res_2025-12-25-23h49m/config.yaml"
ckpt_path = "/data/hdd0/xiaobin.rong/experiments/study_lm/exp_UniPASE/exp_postnet_res_2025-12-25-23h49m/checkpoints/model_190.tar"
save_path = "/data/hdd0/xiaobin.rong/pretrained/UniPASE/PostNet.pt"

config = OmegaConf.load(cfg_path)
config =  OmegaConf.to_container(config)
state_dict = torch.load(ckpt_path, map_location='cpu')

# print(state_dict.keys())
# exit()
new_dict = {}

if 'generator' in state_dict.keys():
    model_dict = state_dict['generator']
elif 'model' in state_dict.keys():
    model_dict = state_dict['model']
else:
    raise ValueError("Keys mismatch!")

new_dict['model'] = model_dict
new_dict['cfg'] = config['postnet_config']
# new_dict['info'] = config

print(new_dict.keys())

torch.save(new_dict, save_path)

