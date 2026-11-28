import argparse
import glob
import os
import time
import cv2
import numpy as np
from PIL import Image
import torch
from model_utils.pipeline_ops import find_seg,load_seg,mk_edg,mk_inp,norm_stg,run_net,wrp_img
from model_utils.utils_model import find_pt
from networks.d2dewarp_model import D2DewarpModel

Dev=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def gradient(image):
	return mk_edg(image,use_aa=False,use_ec=False)

def get_args():
	ps=argparse.ArgumentParser()
	ps.add_argument('--input_size',type=int,default=448,help='image size')
	ps.add_argument('--model_path',default='./d2dewarp.pt',help='model path')
	ps.add_argument('--seg_path',default='',help='path to seg.pth for seg stage')
	ps.add_argument('--img_path',default='./distorted/',help='image path or folder')
	ps.add_argument('--save_path',default='./rectified/',help='save path')
	ps.add_argument('--stages',nargs='+',default=None,help='Stage names e.g. aa seg ec bdr bic lit')
	ps.add_argument('--hv_out_chans',type=int,default=1,help='h line and v line output channels')
	ps.add_argument('--d_model',type=int,default=448,help='last layer dim in UNet and all layers in attention')
	ps.add_argument('--in_chans',type=int,default=4,help='input channels')
	return ps.parse_args()

def predict(img_path,save_path,filename,recti_model,input_size=448,Pre_t=(),Pst_t=(),seg_net=None):
	assert os.path.exists(img_path),f'Incorrect Image Path: {img_path}'
	os.makedirs(save_path,exist_ok=True)
	dw_pth=os.path.join(save_path,'dewarp')
	ph_pth=os.path.join(save_path,'pred_h')
	pv_pth=os.path.join(save_path,'pred_v')
	os.makedirs(dw_pth,exist_ok=True)
	os.makedirs(ph_pth,exist_ok=True)
	os.makedirs(pv_pth,exist_ok=True)
	img=np.array(Image.open(img_path).convert("RGB"))
	img_h,img_w,_=img.shape
	Cache_map={'rgb':{},'edg':{}}
	_,in_448,ed_448=mk_inp(img,input_size,Pre_t,Cache_map,seg_net,Dev)
	recti_model.eval()
	t0=time.time()
	pred_h_lst,pred_v_lst,pred_bm=run_net(recti_model,in_448,ed_448,Dev)
	ps_time=time.time()-t0
	img_geo=wrp_img(img,pred_bm,input_size,Pst_t,Dev)
	base_nm=os.path.basename(filename)
	cv2.imwrite(os.path.join(dw_pth,base_nm),img_geo[:,:,::-1])
	pred_h=(pred_h_lst[-1].squeeze(0).cpu().numpy().transpose(1,2,0)>0.2)*255.0
	cv2.imwrite(os.path.join(ph_pth,base_nm),cv2.resize(pred_h.astype(np.uint8),(img_w,img_h)))
	pred_v=(pred_v_lst[-1].squeeze(0).cpu().numpy().transpose(1,2,0)>0.2)*255.0
	cv2.imwrite(os.path.join(pv_pth,base_nm),cv2.resize(pred_v.astype(np.uint8),(img_w,img_h)))
	return ps_time

def main():
	args=get_args()
	print(f"Device: {Dev}")
	Pre_t,Pst_t=norm_stg(args.stages) if args.stages else ((),())
	mod=D2DewarpModel(img_size=args.input_size,in_chans=args.in_chans,hv_out_chans=args.hv_out_chans,d_model=args.d_model).to(Dev)
	p_mod=find_pt(args.model_path)
	try:
		ckpt=torch.load(p_mod,map_location=Dev,weights_only=False)
	except TypeError:
		ckpt=torch.load(p_mod,map_location=Dev)
	Sd=ckpt['state_dict'] if isinstance(ckpt,dict) and 'state_dict' in ckpt else ckpt
	Mod_sd=mod.state_dict()
	New_sd={}
	for k,v in Sd.items():
		nm=k[7:] if k.startswith('module.') else k
		New_sd[nm if nm in Mod_sd else k]=v
	Mod_sd.update({k:v for k,v in New_sd.items() if k in Mod_sd})
	mod.load_state_dict(Mod_sd)
	seg_net=None
	if('seg' in Pre_t):
		sp=find_seg(args.seg_path,p_mod,None)
		if(not sp): raise FileNotFoundError("Stage 'seg' requires seg.pth")
		seg_net=load_seg(sp,Dev)
	print('Model loaded successfully')
	Files=glob.glob(os.path.join(args.img_path,"*")) if os.path.isdir(args.img_path) else [args.img_path]
	tot_tm=0.0
	img_n=0
	for fn in Files:
		if(not fn.lower().endswith(('.png','.jpg','.jpeg','.bmp'))): continue
		print("Processing:",fn)
		base=os.path.splitext(os.path.basename(fn))[0]
		tot_tm+=predict(fn,args.save_path,base+".png",mod,input_size=args.input_size,Pre_t=Pre_t,Pst_t=Pst_t,seg_net=seg_net)
		img_n+=1
	if(img_n>0): print('FPS: %.1f'%(img_n/max(tot_tm,1e-5)))

if __name__=='__main__':
	main()
