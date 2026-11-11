"""实践一入口：训练、恢复、对照与同一窗口的注意力核对。"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from reporting import RESULTS, diagram, heatmaps, loss_plot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'week07'))
from data import prepare_series, train_loader
from evaluation import full_mse, predict_raw, regression_metrics
from models import OilLSTM
from attention_model import SingleHeadAttention
from training import train


def main():
    torch.set_num_threads(2); torch.manual_seed(42)
    RESULTS.mkdir(exist_ok=True)
    frame, groups, mean, std = prepare_series()
    tr, val = groups['train'], groups['validation']
    assert tr['x_tensor'].shape == (8616,24,1) and val['x_tensor'].shape == (2880,24,1)
    model = SingleHeadAttention()
    history, epoch, best, first = train(model, tr, val, train_loader(tr), full_mse)
    torch.save(model.state_dict(), RESULTS/'attention_best.pt')
    restored = SingleHeadAttention(); restored.load_state_dict(torch.load(RESULTS/'attention_best.pt',map_location='cpu',weights_only=True)); restored.eval()
    assert abs(full_mse(restored,val)-best) < 1e-7
    meta=json.loads((ROOT/'week07/results/lstm_best_metadata.json').read_text(encoding='utf-8'))
    assert np.isclose(mean,meta['ot_train_mean']) and np.isclose(std,meta['ot_train_std_ddof0'])
    lstm=OilLSTM(meta['hidden_size']); lstm.load_state_dict(torch.load(ROOT/'week07/results/lstm_best.pt',map_location='cpu',weights_only=True)); lstm.eval()
    metrics=[]
    for name, net in [('LSTM',lstm),('single_head_attention',restored)]:
        metrics.append({'model':name,'split':'validation','n_samples':len(val['y']),**regression_metrics(val['y'],predict_raw(net,val,mean,std))})
    pd.DataFrame(metrics).to_csv(RESULTS/'validation_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(history).to_csv(RESULTS/'history.csv',index=False,encoding='utf-8-sig')
    t=int(val['target_index'][0]); start=str(frame.date.iloc[t-24]); last=str(frame.date.iloc[t-1]); target=str(frame.date.iloc[t])
    with torch.no_grad(): pred,d=restored(val['x_tensor'][:1],return_details=True)
    for key in ('Q','K','V','Z'): assert d[key].shape==(1,24,16)
    for key in ('S','A'): assert d[key].shape==(1,24,24)
    assert pred.shape==(1,1)
    row_error=float((d['A'].sum(dim=-1)-1).abs().max())
    z_error=float((d['A'][:,-1,:] @ d['V'] - d['Z'][:,-1,:]).abs().max())
    assert row_error<1e-6 and z_error<1e-6
    report={'window_start':start,'window_end':last,'target_time':target,'target_index':t,'best_epoch':epoch,'best_validation_mse':best,'train_mean':mean,'train_std':std,'score_24_3':d['S'][0,23,2].item(),'weight_24_3':d['A'][0,23,2].item(),'last_row_sum':d['A'][0,23,:].sum().item(),'max_row_sum_error':row_error,'z_max_error':z_error,'first_batch':first,'metrics':metrics}
    (RESULTS/'checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    diagram('lstm',start,last,target); diagram('attention',start,last,target)
    heatmaps(d['S'][0].numpy(),d['A'][0].numpy(),target); loss_plot(history,epoch)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
