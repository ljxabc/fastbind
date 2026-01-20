import pickle
import os
from sklearn.metrics import mean_absolute_error
from rdkit import Chem
from rdkit.Chem import AllChem

directory = '/home/2023/23ljx/GAABind/casf2016_predict_result2'
files_and_folders = os.listdir(directory)
files_and_folders = [x for x in files_and_folders if x != 'inference.out.pkl']
files_and_folders = [x for x in files_and_folders if x != 'cache']

with open('rems_results.txt', 'w') as fff:
    for each_ligand in files_and_folders:
        lig = each_ligand + '.pkl'
        with open(os.path.join('/home/2023/23ljx/GAABind/dataset/PDBBind/processed/', each_ligand + '.pkl'), 'rb') as file:
            data = pickle.load(file)
            true_coord = data['holo_coordinates'].tolist()
        # 加载SDF文件
        # sdf_file = '/home/2023/23ljx/GAABind/casf2016_predict_result/1a30/ligand.sdf'
        ligand_path = '/home/2023/23ljx/GAABind/casf2016_predict_result2/' + each_ligand + '/'
        sdf_file = os.path.join(ligand_path, 'ligand.sdf')
        supplier = Chem.SDMolSupplier(sdf_file)
        predict_coord = []
        # 遍历文件中的每个分子
        for mol in supplier:
            if mol is not None:
                # 获取并输出每个原子的3D坐标
                for atom in mol.GetAtoms():
                    atom_index = atom.GetIdx()
                    conf = mol.GetConformer()  # 获取3D结构
                    position = conf.GetAtomPosition(atom_index)
                    predict_coord.append([position.x,position.y,position.z])

        mae = mean_absolute_error(true_coord, predict_coord)
        # if mae > 1.50:
        #     continue
        fff.write(f"{mae}\n")

# # 打开pkl文件
# with open('/home/2023/23ljx/GAABind/dataset/PDBBind/processed/1a30.pkl', 'rb') as file:
#     data = pickle.load(file)
#     true_coord = data['holo_coordinates'].tolist()
#     # print(true_coord)


# # 加载SDF文件
# sdf_file = '/home/2023/23ljx/GAABind/casf2016_predict_result/1a30/ligand.sdf'
# supplier = Chem.SDMolSupplier(sdf_file)
# predict_coord = []

# # 遍历文件中的每个分子
# for mol in supplier:
#     if mol is not None:
#         # 获取并输出每个原子的3D坐标
#         for atom in mol.GetAtoms():
#             atom_index = atom.GetIdx()
#             conf = mol.GetConformer()  # 获取3D结构
#             position = conf.GetAtomPosition(atom_index)
#             predict_coord.append([position.x,position.y,position.z])

# # print(true_coord)
# # print(predict_coord)
# mae = mean_absolute_error(true_coord, predict_coord)
# print(mae)