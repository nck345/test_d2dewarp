import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from networks.u2net_seg import U2NETP

Pre_ord=('aa','seg','ec')
Pst_ord=('bdr','bic','lit')
All_stgs=Pre_ord+Pst_ord

def norm_stg(raw_lst):
	Stg_set=set()
	for tok in raw_lst:
		for sub in str(tok).replace(',','+').split('+'):
			s=sub.strip().lower()
			if(not s or s in ('d2dewarp','base','none')): continue
			if(s not in All_stgs): raise ValueError(f"Unknown stage '{s}'. Valid: {All_stgs}")
			Stg_set.add(s)
	Pre_lst=[s for s in Pre_ord if s in Stg_set]
	Pst_lst=[s for s in Pst_ord if s in Stg_set]
	return tuple(Pre_lst),tuple(Pst_lst)

def cfg_nm(Pre_t,Pst_t,base_nm='d2dewarp'):
	Stgs=list(Pre_t)+list(Pst_t)
	if(not Stgs): return 'D2Dewarp' if base_nm=='d2dewarp' else base_nm
	return '+'.join([base_nm]+Stgs)

def bld_ste(base_nm='d2dewarp'):
	Cfgs=[]
	Cur_pre=[]
	for s in Pre_ord:
		Cur_pre.append(s)
		Cfgs.append((cfg_nm(tuple(Cur_pre),(),base_nm),tuple(Cur_pre),()))
	Cur_pst=[]
	for s in Pst_ord:
		Cur_pst.append(s)
		Cfgs.append((cfg_nm(Pre_ord,tuple(Cur_pst),base_nm),Pre_ord,tuple(Cur_pst)))
	return Cfgs

def prs_cfgs(Cfg_lst,base_nm='d2dewarp'):
	Out_lst=[]
	for nm in Cfg_lst:
		s=nm.strip()
		if(s.lower() in ('d2dewarp','base','baseline')):
			Out_lst.append(('D2Dewarp',(),()))
			continue
		Pre_t,Pst_t=norm_stg([s])
		Out_lst.append((cfg_nm(Pre_t,Pst_t,base_nm),Pre_t,Pst_t))
	return Out_lst

def find_seg(seg_pth,mod_pth='',bs_dir=None):
	Cands=[]
	if(seg_pth): Cands.append(seg_pth)
	if(mod_pth): Cands.append(os.path.join(os.path.dirname(os.path.abspath(mod_pth)),'seg.pth'))
	if(bs_dir): Cands.append(os.path.join(bs_dir,'model_pretrained','seg.pth'))
	Cands.append('./model_pretrained/seg.pth')
	for c in Cands:
		if(c and os.path.exists(c)): return c
	return ''

def load_seg(seg_pth,dev):
	net=U2NETP(in_ch=3,out_ch=1).to(dev)
	try:
		sd=torch.load(seg_pth,map_location=dev,weights_only=False)
	except TypeError:
		sd=torch.load(seg_pth,map_location=dev)
	if(isinstance(sd,dict) and 'state_dict' in sd): sd=sd['state_dict']
	New_sd={}
	for k,v in sd.items():
		nm=k[6:] if k.startswith('model.') else k
		if(nm.startswith('module.')): nm=nm[7:]
		New_sd[nm]=v
	net.load_state_dict(New_sd,strict=True)
	net.eval()
	print(f"Loaded U2NETP seg weights from {seg_pth}: {len(New_sd)} keys")
	return net

def get_fg(img_rgb,seg_net,dev,in_sz=448):
	if(seg_net is None): return None
	im_288=cv2.resize(img_rgb,(288,288),interpolation=cv2.INTER_AREA)/255.0
	t=torch.from_numpy(im_288.transpose(2,0,1)).float().unsqueeze(0).to(dev)
	with torch.no_grad():
		d0=seg_net(t)[0][0,0].cpu().numpy()
	bw=(d0>0.35).astype(np.uint8)
	pad_bw=cv2.copyMakeBorder(bw,1,1,1,1,cv2.BORDER_CONSTANT,value=0)
	cv2.floodFill(pad_bw,np.zeros((292,292),np.uint8),(0,0),2)
	fg=(pad_bw[1:-1,1:-1]!=2).astype(np.uint8)
	fg_r=float(fg.mean())
	if(fg_r<0.20 or fg_r>=0.78): return None
	soft=cv2.GaussianBlur(cv2.dilate(fg,np.ones((15,15),np.uint8)).astype(np.float32),(15,15),0)
	return cv2.resize(soft,(in_sz,in_sz),interpolation=cv2.INTER_LINEAR)

def mk_edg(img_rgb,use_aa=False,use_ec=False):
	gray=cv2.cvtColor(img_rgb,cv2.COLOR_RGB2GRAY if use_aa else cv2.COLOR_BGR2GRAY)
	bl=cv2.GaussianBlur(gray,(3,3),0)
	dt=cv2.CV_32F if use_ec else cv2.CV_64F
	sx=cv2.Sobel(bl,dt,1,0,ksize=3)
	sy=cv2.Sobel(bl,dt,0,1,ksize=3)
	gr=np.sqrt(sx**2+sy**2)
	if(use_ec):
		pv=np.percentile(gr,99.8)
		if(pv>1e-6): return (np.clip(gr/pv,0.0,1.0)*255.0).astype(np.uint8)
		return np.zeros_like(gray,dtype=np.uint8)
	return cv2.normalize(gr,None,0,255,cv2.NORM_MINMAX,cv2.CV_8U)

def mk_inp(img_rgb,in_sz,Pre_t,Cache_map,seg_net,dev):
	use_aa='aa' in Pre_t
	use_seg='seg' in Pre_t
	use_ec='ec' in Pre_t
	k_rgb=use_aa
	if(k_rgb not in Cache_map['rgb']):
		if(use_aa): Cache_map['rgb'][k_rgb]=cv2.resize(img_rgb,(in_sz,in_sz),interpolation=cv2.INTER_AREA)/255.0
		else: Cache_map['rgb'][k_rgb]=cv2.resize(img_rgb,(in_sz,in_sz))/255.0
	k_edg=(use_aa,use_ec)
	if(k_edg not in Cache_map['edg']):
		raw_ed=mk_edg(img_rgb,use_aa=use_aa,use_ec=use_ec)[:,:,np.newaxis]
		if(use_aa): Cache_map['edg'][k_edg]=cv2.resize(raw_ed.astype(np.uint8),(in_sz,in_sz),interpolation=cv2.INTER_AREA)/255.0
		else: Cache_map['edg'][k_edg]=cv2.resize(raw_ed.astype(np.uint8),(in_sz,in_sz))/255.0
	ed_448=Cache_map['edg'][k_edg]
	if(use_seg):
		if('fg' not in Cache_map): Cache_map['fg']=get_fg(img_rgb,seg_net,dev,in_sz)
		soft_fg=Cache_map['fg']
		if(soft_fg is not None): ed_448=ed_448*(0.45+0.55*soft_fg)
	else: soft_fg=None
	eff_key=(use_aa,use_ec,use_seg and (soft_fg is not None))
	return eff_key,Cache_map['rgb'][k_rgb],ed_448

def run_net(net,in_448,ed_448,dev):
	with torch.no_grad():
		in_t=torch.from_numpy(in_448).permute(2,0,1).unsqueeze(0).to(dev)
		ed_t=torch.from_numpy(ed_448).unsqueeze(0).unsqueeze(0).to(dev)
		x=torch.cat((in_t.float(),ed_t.float()),dim=1)
		pred_h,pred_v,pred_bm=net(x)
	return pred_h,pred_v,pred_bm

def fix_lit(img_rgb):
	lab=cv2.cvtColor(img_rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
	L=lab[:,:,0]
	sh,sw=L.shape
	sc_l=256.0/max(sh,sw)
	Ls=cv2.resize(L,(max(16,int(sw*sc_l)),max(16,int(sh*sc_l))),interpolation=cv2.INTER_AREA)
	k=max(15,int(round(max(Ls.shape)*0.08))|1)
	bg=cv2.morphologyEx(Ls,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
	bg=cv2.GaussianBlur(bg,(k,k),0)
	bg_up=cv2.resize(bg,(sw,sh),interpolation=cv2.INTER_CUBIC)
	ref_l=np.percentile(bg_up,92)
	gain=np.clip(ref_l/np.maximum(bg_up,45.0),1.0,1.40)
	w_ppr=np.clip((L-55.0)/55.0,0.0,1.0)*0.30
	lab[:,:,0]=np.clip(L*(1.0-w_ppr+w_ppr*gain),0.0,255.0)
	return cv2.cvtColor(lab.astype(np.uint8),cv2.COLOR_LAB2RGB)

def wrp_img(img_rgb,pred_bm,in_sz,Pst_t,dev,im_t=None):
	use_bic='bic' in Pst_t
	use_bdr=('bdr' in Pst_t) or use_bic
	use_lit='lit' in Pst_t
	img_h,img_w,_=img_rgb.shape
	sc=1.0 if use_bdr else 1.004
	bm=(2.0*(pred_bm/float(in_sz))-1.0)*sc
	if(use_bdr): bm=bm.clamp(-1.0,1.0)
	bm_cpu=bm.cpu()
	bm0=bm_cpu[0,0].numpy()
	bm1=bm_cpu[0,1].numpy()
	if(use_bic):
		bm0=cv2.bilateralFilter(bm0.astype(np.float32),d=5,sigmaColor=0.04,sigmaSpace=1.5)
		bm1=cv2.bilateralFilter(bm1.astype(np.float32),d=5,sigmaColor=0.04,sigmaSpace=1.5)
		bm0=cv2.resize(bm0,(img_w,img_h),interpolation=cv2.INTER_CUBIC)
		bm1=cv2.resize(bm1,(img_w,img_h),interpolation=cv2.INTER_CUBIC)
		imode='bicubic'
	else:
		bm0=cv2.blur(cv2.resize(bm0,(img_w,img_h)),(3,3))
		bm1=cv2.blur(cv2.resize(bm1,(img_w,img_h)),(3,3))
		imode='bilinear'
	lbl=torch.from_numpy(np.stack([bm0,bm1],axis=2)).unsqueeze(0).to(dev)
	if(im_t is None): im_t=torch.from_numpy(img_rgb/255.0).permute(2,0,1).unsqueeze(0).float().to(dev)
	pad_m='border' if use_bdr else 'zeros'
	with torch.no_grad():
		out=F.grid_sample(im_t,lbl,mode=imode,padding_mode=pad_m,align_corners=True)
		if(use_bdr): out=out.clamp(0.0,1.0)
		img_geo=(out[0]*255.0).permute(1,2,0).cpu().numpy().astype(np.uint8)
	if(use_lit): img_geo=fix_lit(img_geo)
	return img_geo
