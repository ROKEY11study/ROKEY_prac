"""Execute reproducible Phase A and pilot visualizations."""
import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def run(root,data):
    notebook=nbformat.v4.new_notebook()
    cell=nbformat.v4.new_code_cell
    notebook.cells=[
        nbformat.v4.new_markdown_cell("# 7차 AI Hub RGB-D 흡착 연구\n\nZIP에서 선택적으로 실제 데이터를 읽는다. 3D 방향/물리 단위는 검증 대기 상태다."),
        cell(f"""from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display,Image
sys.path.insert(0,{str(Path(__file__).resolve().parent)!r})
from aihub_suction_data import GraspPoseDataset
from aihub_suction_yolo import polygons
root=Path({str(root)!r})
data=Path({str(data)!r})
figures=root/'figures'
figures.mkdir(exist_ok=True)
def save(fig,name):
    path=figures/(name+'.png')
    fig.tight_layout()
    fig.savefig(path,dpi=150)
    plt.close(fig)
    display(Image(filename=str(path)))
display(json.loads((root/'inventory.json').read_text()))
display(pd.read_csv(root/'split_summary.csv'))"""),
        cell("""geo=pd.read_parquet(root/'geometry_labels.parquet')
fig,axs=plt.subplots(2,2,figsize=(12,8))
geo.product_class.value_counts().head(14).plot.barh(ax=axs[0,0],title='Most frequent product classes')
geo.groupby(['split','grasp_success']).size().unstack().plot.bar(ax=axs[0,1],title='Recorded trial outcomes')
axs[1,0].hist((geo.direction_norm-1)*1e6,bins=50)
axs[1,0].set(title='Direction triplet magnitude',xlabel='(norm − 1) × 1e6')
axs[1,1].hist(geo.orthogonality_error,bins=40)
axs[1,1].set_title('Rotation orthogonality residual')
save(fig,'label_audit')
display(pd.read_csv(root/'loader_benchmark.csv'))"""),
        cell("""df=pd.read_parquet(root/'manifest.parquet')
ds=GraspPoseDataset(data,df,'val')
case=ds[8]
depth=case['depth']
fig,axs=plt.subplots(1,3,figsize=(15,5))
axs[0].imshow(case['rgb'])
axs[0].set_title('Product RGB')
good=depth[depth>0]
lo,hi=np.percentile(good,[5,95])
axs[1].imshow(np.ma.masked_where(depth==0,depth),cmap='viridis',vmin=lo,vmax=hi)
axs[1].set_title('Depth raw code')
axs[2].imshow(case['rgb'])
for obj in case['label'].get('objects',[]):
    for poly in polygons(obj.get('segmentation_points')):
        p=np.vstack([poly,poly[:1]])
        axs[2].plot(p[:,0],p[:,1],c='cyan',lw=.8)
for obj in case['label'].get('human_annotation_grasp',[]):
    for poly in polygons(obj.get('annotation_points')):
        p=np.vstack([poly,poly[:1]])
        axs[2].plot(p[:,0],p[:,1],c='lime',lw=.8)
g=case['label']['grip_data']['grip_2d_pose']
axs[2].scatter(g['x'],g['y'],c='red',s=35)
axs[2].set_title('Instance / human region / recorded point')
for ax in axs: ax.axis('off')
save(fig,'rgbd_overlay')"""),
        cell("""if (root/'rgbd_pilot.csv').exists():
    values=pd.read_csv(root/'rgbd_pilot.csv')
    display(values)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    values.set_index('mode')[['point_mean_pixels','image_center_mean_pixels']].plot.bar(ax=axs[0],title='Successful trials · 2D point error')
    values.set_index('mode')[['success_ap','success_auc']].plot.bar(ax=axs[1],title='Offline recorded outcome association')
    save(fig,'pilot_comparison')
if (root/'outcome_calibration.csv').exists():
    display(pd.read_csv(root/'outcome_calibration.csv'))
    curve=pd.read_parquet(root/'outcome_calibration_curves.parquet')
    calibration=pd.read_csv(root/'outcome_reliability.csv')
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    for ax,name in zip(axs[:2],('pr','roc')):
        for method, section in curve[(curve.curve==name)&(curve.calibration!='platt')].groupby('method'):
            ax.plot(section.x,section.y,label=method)
        ax.set(title=name.upper(),xlabel='Recall' if name=='pr' else 'False positive rate',
               ylabel='Precision' if name=='pr' else 'True positive rate')
    for method, section in calibration[calibration.method.eq('forest_surface')].groupby('calibration'):
        axs[2].plot(section.predicted,section.observed,'o-',label=method)
    axs[2].plot([0,1],[0,1],'k--')
    axs[2].set(title='Recorded outcome calibration',xlabel='Predicted',ylabel='Observed')
    for ax in axs: ax.legend(fontsize=7)
    save(fig,'outcome_calibration')
for filename in ('linked_split_summary.csv','verified_split_summary.csv','robot_tf_audit.csv','chessboard_tf_audit.csv'):
    if (root/filename).exists(): display(pd.read_csv(root/filename))""")]
    notebook.cells.extend([
        cell("""from IPython.display import Image
for filename in ('depth_inventory_summary.json','depth_split_distribution.csv',
                 'detection_resolution_comparison.csv','offline_goal_ablation_bootstrap.csv',
                 'offline_goal_weighted_knn.csv','io_benchmark_comparison.csv'):
    path = root / filename
    if path.is_file():
        display(pd.read_json(path, typ='series').to_frame(filename) if path.suffix == '.json'
                else pd.read_csv(path))
for filename in ('depth_split_distribution.png','yolo_learning_curves.png'):
    path = root / 'figures' / filename
    if path.is_file():
        display(Image(filename=str(path)))
for path in sorted((root / 'figures').glob('detection_miss_*.jpg'))[:2]:
    display(Image(filename=str(path)))"""),
    ])
    notebook.cells.append(cell("""import json
from aihub_suction_surface import neighbor_points
from aihub_suction_surface_robust import pca
example_path = root/'example_selected_observations.json'
if example_path.is_file():
    observation = json.loads(example_path.read_text())['product_observation']
    selected = GraspPoseDataset(data, root/'manifest_rgbd_verified.parquet', 'val')
    position = selected.rows.index[selected.rows.sample_id.eq(observation['sample_id'])][0]
    sample = selected[position]
    selected.store.close()
    intr = sample['label']['camera_info']['camera_intrinsic_param']
    locations = observation['pixel_candidate']
    if locations:
        neighborhood = neighbor_points(sample['depth'], intr, *locations, radius=23)
        if neighborhood:
            cloud, center, valid = neighborhood
            normal, residual = pca(cloud, center)
            cloud = cloud - cloud.mean(0)
            figure = plt.figure(figsize=(8,6))
            ax=figure.add_subplot(111, projection='3d')
            ax.scatter(*cloud.T,s=12,c=cloud[:,2],cmap='viridis',label='Valid Depth neighbors')
            radius = max(np.ptp(cloud,axis=0)) * .6
            ax.quiver(0,0,0,*normal,length=radius,color='tab:orange',label='PCA normal')
            learned = observation['learned_axis']
            if learned:
                axis=np.array(learned['axis_camera'])
                z=np.stack((-axis,axis))*radius
                ax.plot(*z.T,color='tab:red',label='PointNet axis (sign free)')
            ax.set(xlabel='Centered X (raw-code coordinates)',ylabel='Centered Y (raw-code coordinates)',
                   zlabel='Centered Z (raw-code coordinates)',title='Local surface at a predicted suction pixel')
            ax.set_box_aspect([1,1,1])
            ax.legend()
            save(figure,'predicted_point_cloud')
for filename in ('yolo_data_size_curve.csv','affordance_verified/affordance.csv',
                 'pointnet_verified/test_point_transfer.csv','mask_fusion_verified/held_point_paired_bootstrap.csv',
                 'phase6_7_shared_endpoint_comparison.csv','predicted_offline_context/context_paired_bootstrap.csv',
                 'yolo_verified_holdout/held_metrics.csv','selected_inference_benchmark.csv',
                 'yolo_domain_verified/held_domain_iou_bootstrap.csv','segmentation_pareto.csv'):
    if (root/filename).is_file(): display(pd.read_csv(root/filename))
for chart in ('yolo_data_size_curve.png','segmentation_pareto.png'):
    if (root/'figures'/chart).is_file(): display(Image(filename=str(root/'figures'/chart)))"""))
    notebook.cells.append(cell("""eda=root/'full_eda'
if (eda/'summary.json').is_file():
    display(json.loads((eda/'summary.json').read_text()))
    display(pd.read_csv(eda/'camera_summary.csv'))
    instances=pd.read_parquet(eda/'product_instances.parquet',columns=['bbox_center_x','bbox_center_y','bbox_width','bbox_height','polygon_area_sum','occlusion','package_type'])
    fig,axs=plt.subplots(2,2,figsize=(11,8))
    locations=instances[['bbox_center_x','bbox_center_y']].dropna()
    axs[0,0].hexbin(locations.bbox_center_x,locations.bbox_center_y,gridsize=40,mincnt=1,bins='log')
    axs[0,0].invert_yaxis()
    axs[0,0].set(title='Product centers',xlabel='Normalized image x',ylabel='Normalized image y')
    axs[0,1].hist(np.log10(instances.polygon_area_sum.dropna()),bins=60)
    axs[0,1].set(title='Summed polygon area',xlabel='log10(fraction of image)')
    instances.occlusion.value_counts().plot.bar(ax=axs[1,0],title='Occlusion field values')
    instances.package_type.map({'없음':'None','비닐':'Plastic film','에어캡':'Bubble wrap','종이':'Paper'}).value_counts().plot.bar(ax=axs[1,1],title='Package type field values')
    save(fig,'product_geometry_eda')
    robot=pd.read_csv(eda/'robot_behavior_speed_trajectory.csv')
    robot['behavior'].map({'상품 파지':'Grasp','파지 실패':'Grasp failure','상품 이송':'Transfer','상품 하역':'Unload',
                           '상품 이송 실패':'Transfer failure','이송 위치로 이동':'Move to transfer position'}).fillna(robot.behavior).to_frame('name').join(robot[['count','research_split']]).pivot_table(index='name',columns='research_split',values='count',aggfunc='sum').plot.barh(figsize=(9,5),title='Recorded robot behavior counts')
    save(plt.gcf(),'robot_behavior_counts')
if (eda/'joint_projection.parquet').is_file() and (eda/'caption_projection.parquet').is_file():
    joints=pd.read_parquet(eda/'joint_projection.parquet')
    caption=pd.read_parquet(eda/'caption_projection.parquet')
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for cohort, section in joints.groupby('research_split'):
        axs[0].scatter(section.pc1,section.pc2,label=cohort,s=7,alpha=.4)
    axs[0].set(title='Measured six-joint configurations',xlabel='PC 1',ylabel='PC 2')
    held=caption.loc[caption.role.eq('holdout')]
    for modality, section in held.groupby('modality'):
        axs[1].scatter(section.pc1,section.pc2,label=modality,s=10,alpha=.65)
    for _, pair in held.groupby('sample_id',sort=False):
        axs[1].plot(pair.pc1,pair.pc2,color='gray',alpha=.14,linewidth=.6)
    axs[1].set(title='Held image–caption pairs in the shared projection',xlabel='PC 1',ylabel='PC 2')
    for ax in axs: ax.legend()
    save(fig,'joint_and_caption_embeddings')
for fname in ('selected_api_held/test_points.png','selected_api_held/holdout_points.png'):
    if (root/fname).is_file(): display(Image(filename=str(root/fname)))
for fname in ('selected_api_held/metrics.csv','joint_retrieval_verified/metrics.csv','joint_retrieval_verified/paired_bootstrap.csv'):
    if (root/fname).is_file(): display(pd.read_csv(root/fname))"""))
    notebook.cells.append(cell("""taxonomy=root/'product_taxonomy'
if (taxonomy/'aggregate.csv').is_file():
    display(pd.read_csv(taxonomy/'aggregate.csv'))
    display(pd.read_csv(taxonomy/'packaging_surface_f1.csv'))
    for model in ('class_agnostic','multiclass'):
        display(pd.read_csv(taxonomy/(model+'_lowest10.csv')))
    display(pd.read_csv(taxonomy/'multiclass_wrong_product_pairs.csv').head(10))
    a=pd.read_csv(taxonomy/'class_agnostic_per_product.csv')
    b=pd.read_csv(taxonomy/'multiclass_per_product.csv')
    fig,ax=plt.subplots(figsize=(9,5))
    bins=np.linspace(0,1,21)
    ax.hist(a.f1,bins=bins,alpha=.65,label='Localization only')
    ax.hist(b.f1,bins=bins,alpha=.65,label='Semantic detection')
    ax.set(title='Distribution of F1 across the 198 held product categories',xlabel='Per-product F1',ylabel='Number of categories')
    ax.legend()
    save(fig,'product_198_f1_distribution')"""))
    out=NotebookClient(notebook,kernel_name="python3",timeout=180).execute()
    nbformat.write(out,root/"suction_phase7.ipynb")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("data",type=Path)
    run(**vars(p.parse_args()))
