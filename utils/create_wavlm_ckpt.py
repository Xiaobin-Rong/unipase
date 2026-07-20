import sys
sys.path.append("..")
import torch
from models.wavlm.feature_extractor_plc import WavLM_feat

model = WavLM_feat()
ckpt_finetuned = "/data/hdd0/xiaobin.rong/experiments/study_lm/exp_UniPASE/exp_dewavlm-omni-R_2026-03-09-23h45m/checkpoints/model_010.tar"
checkpoint = torch.load(ckpt_finetuned, map_location="cpu")

model.load_state_dict(checkpoint['model'])

state_dict = {
    "cfg": model.wavlm.cfg.__dict__,
    "model": model.wavlm.state_dict(),
        
    }

save_path = "/data/hdd0/xiaobin.rong/pretrained/UniPASE"
wavlm_ckpt_path_new = f"{save_path}/DeWavLM-Omni.pt"
torch.save(state_dict, wavlm_ckpt_path_new)