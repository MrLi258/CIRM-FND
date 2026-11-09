import torch
import torch.nn.functional as F
from common.modules import grl,js,distribution,entropy
def donors(y,d,generator):
    chosen=[]; valid=[]
    for i in range(len(y)):
        ix=torch.where((y==y[i])&(d!=d[i]))[0].cpu(); ok=len(ix)>0; valid.append(ok)
        chosen.append(int(ix[torch.randint(len(ix),(1,),generator=generator)]) if ok else i)
    return torch.tensor(chosen,device=y.device),torch.tensor(valid,device=y.device)
def perturb(aux,a,index,alpha):
    ht=aux['hc']+(1-alpha)*aux['hs']+alpha*(1-aux['mask'])*aux['u'][index,None,:]
    return (ht*a.unsqueeze(-1)).detach()
def objective(model,h,a,y,d,cfg,donor_rng,alpha_rng,scale=1.):
    o=model.forward_from_hidden(h,a,return_aux=True,domain=d); bce=F.binary_cross_entropy_with_logits(o.logits.float(),y.float(),reduction='none'); loss=bce.mean(); stats={'cls':loss}; mid=cfg['model_id']; aux=o.aux
    if mid in ['vrex','groupdro']:
        risks=torch.stack([bce[d==i].mean() for i in range(cfg['num_domains'])]); assert torch.isfinite(risks).all()
        if mid=='vrex': stats['risk_variance']=risks.var(unbiased=False); loss=risks.mean()+scale*stats['risk_variance']
        else:
            with torch.no_grad(): model.log_q.add_(.01*risks.detach()); model.log_q.sub_(torch.logsumexp(model.log_q,0))
            loss=(model.log_q.exp().detach()*risks).sum(); stats['q']=model.log_q.exp().tolist()
    if mid=='eann_text' or cfg.get('grl_z',False):
        stats['domain_adv']=F.cross_entropy(model.domain_head(grl(aux['z'])).float(),d); loss=loss+.1*scale*stats['domain_adv']
    if mid=='cirm_fnd':
        weights=cfg['loss']; stats['domain_specific']=F.cross_entropy(model.specific(aux['u']).float(),d); stats['domain_adv']=F.cross_entropy(model.invariant(grl(aux['c'])).float(),d)
        ix,valid=donors(y,d,donor_rng); alpha=torch.rand((len(y),1,1),generator=alpha_rng).to(h.device)*cfg.get('alpha_max',.2); ht=perturb(aux,a,ix,alpha)
        route=loss.new_zeros(()); pred=loss.new_zeros(())
        if valid.any() and (weights['route'] or weights['prediction']):
            pert=model.forward_from_hidden(ht,a,True); route=js(aux['g'].detach(),pert.aux['g'])[valid].mean(); pred=js(distribution(o.logits).detach(),distribution(pert.logits))[valid].mean()
            stats['prediction_delta']=(o.logits.sigmoid()-pert.logits.sigmoid()).abs().mean()
        spec=entropy(aux['g']).mean()-entropy(aux['g'].mean(0)); stats.update(route=route,prediction=pred,specialization=spec,donor_ratio=valid.float().mean(),perturb_relative=(ht-h).norm()/h.norm().clamp_min(1e-8),mask_mean=aux['mask'][a.bool()].mean(),mask_quantiles=torch.quantile(aux['mask'][a.bool()].detach(),torch.tensor([.1,.5,.9],device=h.device)).tolist(),expert_mean=aux['g'].mean(0).tolist(),sample_entropy=entropy(aux['g']).mean(),batch_entropy=entropy(aux['g'].mean(0)))
        for key in ['domain_specific','domain_adv','route','prediction','specialization']:
            contribution=scale*weights[key]*stats[key]; stats['weighted_'+key]=contribution; loss=loss+contribution
    stats['total']=loss
    return loss,{k:(v.detach().item() if isinstance(v,torch.Tensor) else v) for k,v in stats.items()}
