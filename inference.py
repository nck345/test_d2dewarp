import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import threading
import time
import warnings
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
from model_utils.pipeline_ops import Pap_ids,bld_ste,cfg_nm,doc_id,fix_lit,mk_edg,mk_inp,norm_stg,prs_cfgs,run_net,wrp_img
from model_utils.utils_model import find_pt
from networks.d2dewarp_model import D2DewarpModel

warnings.filterwarnings('ignore')
Dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def gradient(image):
	return mk_edg(image,use_aa=False)

def load_ckpt(mod,mod_pth,dev):
	cur=find_pt(mod_pth)
	if(cur!=mod_pth): print(f"Checkpoint not found at {mod_pth}, falling back to {cur}")
	mod_pth=cur
	if(not os.path.exists(mod_pth)): raise FileNotFoundError(f"Checkpoint not found at: {mod_pth}")
	try:
		ckpt=torch.load(mod_pth,map_location=dev,weights_only=False)
	except TypeError:
		ckpt=torch.load(mod_pth,map_location=dev)
	if(isinstance(ckpt,dict)):
		if('state_dict' in ckpt): Sd=ckpt['state_dict']
		elif('model' in ckpt): Sd=ckpt['model']
		else: Sd=ckpt
	else: Sd=ckpt
	Mod_sd=mod.state_dict()
	New_sd={}
	for k,v in Sd.items():
		nm=k[7:] if k.startswith('module.') else k
		if(nm in Mod_sd): New_sd[nm]=v
		elif(('module.'+nm) in Mod_sd): New_sd['module.'+nm]=v
		else: New_sd[k]=v
	Mat={k:v for k,v in New_sd.items() if k in Mod_sd}
	print(f"Loading weights from {mod_pth}: matched {len(Mat)} / {len(Mod_sd)} keys")
	Mod_sd.update(Mat)
	mod.load_state_dict(Mod_sd)
	return mod

def sync_ssd(in_dir,bm_nm,Img_lst=None):
	if('/content/drive' not in in_dir or not os.path.exists('/content')): return in_dir
	dst_dir=os.path.join('/content/benchmark_cache',f'crop_{bm_nm}')
	try:
		os.makedirs(dst_dir,exist_ok=True)
		Imgs=Img_lst if Img_lst is not None else [f for f in sorted(os.listdir(in_dir)) if f.lower().endswith(('.png','.jpg','.jpeg','.bmp'))]
		for f in Imgs:
			sp=os.path.join(in_dir,f)
			dp=os.path.join(dst_dir,f)
			if(not os.path.exists(dp) or os.path.getsize(dp)!=os.path.getsize(sp)): shutil.copy2(sp,dp)
		return dst_dir
	except Exception:
		return in_dir

def save_png(out_pth,img_rgb):
	abs_p=os.path.abspath(out_pth)
	tmp_p=f"{abs_p}.{threading.get_ident()}.tmp.png"
	bgr=img_rgb[:,:,::-1]
	for att in range(1,4):
		try:
			os.makedirs(os.path.dirname(abs_p),exist_ok=True)
			cv2.imwrite(tmp_p,bgr)
			os.replace(tmp_p,abs_p)
			return
		except OSError as err:
			if(os.path.exists(tmp_p)):
				try:
					os.remove(tmp_p)
				except Exception:
					pass
			s_err=str(err).lower()
			if('/content/drive' in abs_p and ('107' in s_err or 'transport endpoint' in s_err)):
				try:
					from google.colab import drive
					subprocess.run(['fusermount','-u','-z','/content/drive'],capture_output=True)
					drive.mount('/content/drive',force_remount=True)
				except Exception:
					pass
				time.sleep(float(att))
			elif(att==3): raise
			else: time.sleep(0.3)

def rslv_cfgs(opt):
	if(opt.ablation): return bld_ste('d2dewarp')
	if(opt.configs): return prs_cfgs(opt.configs,'d2dewarp')
	if(opt.stages):
		Pre_t,Pst_t=norm_stg(opt.stages)
		nm=opt.model_tag if opt.model_tag else cfg_nm(Pre_t,Pst_t,'d2dewarp')
		return [(nm,Pre_t,Pst_t)]
	nm=opt.model_tag if opt.model_tag else 'D2Dewarp'
	return [(nm,(),())]

def seed_sib(out_d,bm_nm):
	if(bm_nm=='docunet_130'): sib='docunet_paper_subset'
	elif(bm_nm=='docunet_paper_subset'): sib='docunet_130'
	else: return ''
	par=os.path.dirname(os.path.normpath(out_d))
	return os.path.join(par,sib)

def proc_suite(mod,in_dir,Out_dirs,Cfgs,bm_nm='',resume=False,in_sz=448,use_ssd=True):
	Img_lst=sorted([f for f in os.listdir(in_dir) if f.lower().endswith(('.png','.jpg','.jpeg','.bmp'))])
	if(bm_nm=='docunet_paper_subset'): Img_lst=[f for f in Img_lst if doc_id(f) in Pap_ids]
	if(not Img_lst):
		print(f"No images found in {in_dir}")
		return
	for d in Out_dirs:
		os.makedirs(d,exist_ok=True)
	Sib_dirs=[seed_sib(d,bm_nm) if resume else '' for d in Out_dirs]
	src_dir=sync_ssd(in_dir,bm_nm,Img_lst) if(use_ssd and bm_nm) else in_dir
	tag=bm_nm if bm_nm else os.path.basename(Out_dirs[0])
	t0=time.time()
	skp_cnt=0
	sed_cnt=0
	n_done=0
	Max_q=4
	Futs=[]
	pbar=tqdm(Img_lst,desc=f"{tag:<20}",unit="img",ncols=95)
	with ThreadPoolExecutor(max_workers=2) as Pool:
		for fn in pbar:
			st_nm=os.path.splitext(fn)[0]
			Need_idx=[]
			for idx,out_d in enumerate(Out_dirs):
				out_f=os.path.join(out_d,st_nm+'_geo.png')
				if(resume and os.path.exists(out_f) and os.path.getsize(out_f)>1024): continue
				if(Sib_dirs[idx]):
					sib_f=os.path.join(Sib_dirs[idx],st_nm+'_geo.png')
					if(os.path.exists(sib_f) and os.path.getsize(sib_f)>1024):
						tmp_cp=f"{out_f}.{os.getpid()}.cp.png"
						shutil.copy2(sib_f,tmp_cp)
						os.replace(tmp_cp,out_f)
						sed_cnt+=1
						continue
				Need_idx.append((idx,out_f))
			if(not Need_idx):
				skp_cnt+=1
				continue
			full_pth=os.path.join(src_dir,fn)
			img=np.array(Image.open(full_pth).convert("RGB"))
			im_t=torch.from_numpy(img/255.0).permute(2,0,1).unsqueeze(0).float().to(Dev)
			Cache_map={'rgb':{},'edg':{}}
			Bm_map={}
			Wrp_map={}
			for idx,out_f in Need_idx:
				_,Pre_t,Pst_t=Cfgs[idx]
				eff_k,in_448,ed_448=mk_inp(img,in_sz,Pre_t,Cache_map)
				if(eff_k not in Bm_map):
					_,_,pred_bm=run_net(mod,in_448,ed_448,Dev)
					Bm_map[eff_k]=pred_bm
				pred_bm=Bm_map[eff_k]
				base_pst=tuple(s for s in Pst_t if s!='lit')
				wk=(eff_k,base_pst)
				if(wk not in Wrp_map): Wrp_map[wk]=wrp_img(img,pred_bm,in_sz,base_pst,Dev,im_t=im_t)
				img_geo=fix_lit(Wrp_map[wk]) if('lit' in Pst_t) else Wrp_map[wk]
				while(len(Futs)>=Max_q):
					Futs.pop(0).result()
				Futs.append(Pool.submit(save_png,out_f,img_geo))
				n_done+=1
			if(Dev.type=='cuda'): pbar.set_postfix({'VRAM':f"{torch.cuda.memory_allocated()/(1024**2):.0f}MB"})
		for fut in Futs:
			fut.result()
	el=time.time()-t0
	fps=len(Img_lst)/max(el,1e-5)
	print(f"✅ Hoàn tất [{tag}] ({len(Cfgs)} cấu hình): {len(Img_lst)} ảnh (bỏ qua: {skp_cnt}, kế thừa subset: {sed_cnt}, ghi mới: {n_done} ảnh-cấu hình) trong {el:.1f}s ({fps:.1f} img/s)\n")

def process_folder(model,input_dir,output_dir,benchmark_name='',resume=False,input_size=448,stages=()):
	Cfgs=[(cfg_nm(stages,(),'d2dewarp') if stages else 'D2Dewarp',)+norm_stg(stages)]
	proc_suite(model,input_dir,[output_dir],Cfgs,bm_nm=benchmark_name,resume=resume,in_sz=input_size,use_ssd=False)

def main():
	ps=argparse.ArgumentParser(description="D2Dewarp Inference & Benchmark Evaluation")
	ps.add_argument('--distorted_path','--img_path',default='./distorted/',help='Path to distorted images')
	ps.add_argument('--gsave_path','--save_path',default='./rectified/',help='Path to save dewarped images')
	ps.add_argument('--model_path',default='./model_pretrained/d2dewarp.pt',help='Path to pretrained weights (.pt or .pth)')
	ps.add_argument('--base_dir',default=None,help='Base directory of Document_Dewarp_Benchmark')
	ps.add_argument('--benchmarks',nargs='+',default=None,help='List of benchmarks or all')
	ps.add_argument('--ablation',action='store_true',default=False,help='Run cumulative pre/post ablation suite (aa, gs, bic, lit)')
	ps.add_argument('--configs',nargs='+',default=None,help='List of config names e.g. d2dewarp+aa d2dewarp+aa+gs')
	ps.add_argument('--stages',nargs='+',default=None,help='Stage names for a single run e.g. aa gs bic lit')
	ps.add_argument('--model_tag',default='',help='Custom prediction folder name when using --stages')
	ps.add_argument('--no_ssd_cache',action='store_true',default=False,help='Disable local SSD input caching')
	ps.add_argument('--resume',action='store_true',default=False,help='Skip already dewarped valid files')
	ps.add_argument('--input_size',type=int,default=448,help='Model input size (default: 448)')
	ps.add_argument('--d_model',type=int,default=448,help='Model dimension (default: 448)')
	ps.add_argument('--in_chans',type=int,default=4,help='Input channels (default: 4)')
	ps.add_argument('--hv_out_chans',type=int,default=1,help='HV channels (default: 1)')
	opt=ps.parse_args()
	Cfgs=rslv_cfgs(opt)
	print(f"Thiết bị: {Dev} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
	mod=D2DewarpModel(img_size=opt.input_size,in_chans=opt.in_chans,hv_out_chans=opt.hv_out_chans,d_model=opt.d_model).to(Dev)
	load_ckpt(mod,opt.model_path,Dev)
	mod.eval()
	print(f"Cấu hình chạy ({len(Cfgs)}): {[c[0] for c in Cfgs]}")
	if(opt.base_dir):
		All_bm=['docunet_paper_subset','docunet_130','dir300','docreal']
		Tgt_bm=All_bm if(not opt.benchmarks or 'all' in opt.benchmarks) else opt.benchmarks
		print(f"\n🚀 Bắt đầu nắn phẳng {len(Tgt_bm)} tập benchmark x {len(Cfgs)} cấu hình (Resume: {opt.resume})")
		for bm in Tgt_bm:
			in_d=os.path.join(opt.base_dir,'benchmarks',bm,'crop')
			if(not os.path.exists(in_d) and bm in ('docunet_paper_subset','docunet_130')):
				c_sub=os.path.join(opt.base_dir,'benchmarks','docunet_130','crop')
				in_d=c_sub if os.path.exists(c_sub) else os.path.join(opt.base_dir,'data_benchmark','crop','crop')
			Out_ds=[os.path.join(opt.base_dir,'predictions',c_nm,bm) for c_nm,_,_ in Cfgs]
			proc_suite(mod,in_d,Out_ds,Cfgs,bm_nm=bm,resume=opt.resume,in_sz=opt.input_size,use_ssd=not opt.no_ssd_cache)
	else:
		if(len(Cfgs)==1): Out_ds=[opt.gsave_path]
		else: Out_ds=[os.path.join(opt.gsave_path,c_nm) for c_nm,_,_ in Cfgs]
		proc_suite(mod,opt.distorted_path,Out_ds,Cfgs,resume=opt.resume,in_sz=opt.input_size,use_ssd=False)

if __name__=='__main__':
	main()
