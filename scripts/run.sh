echo "Training Start!!!"
python exp_runner.py --mode train --conf ./confs/demo.conf --scene_name scene0050_00
python exp_runner.py --mode validate_mesh --conf ./confs/demo.conf --is_continue

echo "Evaluation Start!!!"
# python exp_evaluation.py --mode eval_3D_mesh_TSDF --exp_name xxx
# python exp_evaluation.py --mode eval_chamfer --exp_name xxx
# python exp_evaluation.py --mode eval_depth --exp_name xxx
# python exp_evaluation.py --mode eval_semantic_2D --exp_name xxx
# python exp_evaluation.py --mode eval_semantic_3D --exp_name xxx
python exp_evaluation.py --exp_name demo --mode eval_3D_mesh_TSDF