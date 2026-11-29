import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F

Pre_ord=('aa','gs')
Pst_ord=('bic','lit')
All_stgs=Pre_ord+Pst_ord
Pap_ids={'1','2','3','4','5','6','7','9','10','21','22','23','24','27','30','31','32','36','38','40','41','44','45','46','47','48','50','51','52','53'}

def doc_id(fn):
	b=os.path.basename(fn)
	p=b.split('_')[0]
	d=''.join(c for c in p if c.isdigit())
	return d if d else ''.join(c for c in b if c.isdigit())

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

def mk_edg(img_rgb,use_aa=False):
	gray=cv2.cvtColor(img_rgb,cv2.COLOR_RGB2GRAY if use_aa else cv2.COLOR_BGR2GRAY)
	bl=cv2.GaussianBlur(gray,(3,3),0)
	sx=cv2.Sobel(bl,cv2.CV_64F,1,0,ksize=3)
	sy=cv2.Sobel(bl,cv2.CV_64F,0,1,ksize=3)
	gr=np.sqrt(sx**2+sy**2)
	return cv2.normalize(gr,None,0,255,cv2.NORM_MINMAX,cv2.CV_8U)

def mk_inp(img_rgb,in_sz,Pre_t,Cache_map):
	use_aa='aa' in Pre_t
	use_gs='gs' in Pre_t
	if(use_aa not in Cache_map['rgb']):
		if(use_aa or use_gs):
			u8_aa=cv2.resize(img_rgb,(in_sz,in_sz),interpolation=cv2.INTER_AREA)
			Cache_map['rgb'][use_aa]=(u8_aa,u8_aa/255.0)
		else:
			u8_ln=cv2.resize(img_rgb,(in_sz,in_sz))
			Cache_map['rgb'][use_aa]=(u8_ln,u8_ln/255.0)
	u8_sz,in_448=Cache_map['rgb'][use_aa]
	k_edg=(use_aa,use_gs)
	if(k_edg not in Cache_map['edg']):
		if(use_gs):
			Cache_map['edg'][k_edg]=mk_edg(u8_sz,use_aa=use_aa)/255.0
		else:
			raw_ed=mk_edg(img_rgb,use_aa=use_aa)[:,:,np.newaxis]
			if(use_aa): Cache_map['edg'][k_edg]=cv2.resize(raw_ed.astype(np.uint8),(in_sz,in_sz),interpolation=cv2.INTER_AREA)/255.0
			else: Cache_map['edg'][k_edg]=cv2.resize(raw_ed.astype(np.uint8),(in_sz,in_sz))/255.0
	return k_edg,in_448,Cache_map['edg'][k_edg]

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
	use_lit='lit' in Pst_t
	img_h,img_w,_=img_rgb.shape
	bm=((2.0*(pred_bm/float(in_sz))-1.0)*1.004).cpu()
	bm0=bm[0,0].numpy()
	bm1=bm[0,1].numpy()
	if(use_bic):
		bm0=cv2.blur(cv2.resize(bm0,(img_w,img_h),interpolation=cv2.INTER_CUBIC),(3,3))
		bm1=cv2.blur(cv2.resize(bm1,(img_w,img_h),interpolation=cv2.INTER_CUBIC),(3,3))
		imode,pad_m='bicubic','border'
	else:
		bm0=cv2.blur(cv2.resize(bm0,(img_w,img_h)),(3,3))
		bm1=cv2.blur(cv2.resize(bm1,(img_w,img_h)),(3,3))
		imode,pad_m='bilinear','zeros'
	lbl=torch.from_numpy(np.stack([bm0,bm1],axis=2)).unsqueeze(0).to(dev)
	if(im_t is None): im_t=torch.from_numpy(img_rgb/255.0).permute(2,0,1).unsqueeze(0).float().to(dev)
	with torch.no_grad():
		out=F.grid_sample(im_t,lbl,mode=imode,padding_mode=pad_m,align_corners=True)
		if(use_bic): out=out.clamp(0.0,1.0)
		img_geo=(out[0]*255.0).permute(1,2,0).cpu().numpy().astype(np.uint8)
	if(use_lit): img_geo=fix_lit(img_geo)
	return img_geo
