"""PowerGrid dataset: turns the raw .mat cascade files into PyG graphs."""
import os.path as osp
import torch
import mat73
from sklearn.model_selection import train_test_split
import os
from torch_geometric.data import InMemoryDataset, Data, download_url, extract_zip
import torch
from torch_geometric.data import Data
import numpy as np
from utils.gen_utils import from_edge_index_to_adj, padded_datalist


device = torch.device('cpu')


def index_edgeorder(edge_order):
    """Convert the 1-based MATLAB edge order to 0-based indices."""
    return torch.tensor(edge_order["bList"]-1)


class PowerGrid(InMemoryDataset):
    """PyG dataset of cascading-failure graphs for one grid and one task."""
    names = {
        "uk": ["uk", "Uk", "UK", None],
        "ieee24": ["ieee24", "Ieee24", "IEEE24", None],
        "ieee39": ["ieee39", "Ieee39", "IEEE39", None],
        "ieee118": ["ieee118", "Ieee118", "IEEE118", None],
            }

    def __init__(self, root, name, datatype='Binary', transform=None, pre_transform=None, pre_filter=None):
        
        """Set the grid name and task, then load the processed data."""
        self.datatype = datatype.lower()
        self.name = name.lower()
        self.raw_path = os.path.join(root, 'raw')
        self.pre_filter = pre_filter
        self.pre_transform = pre_transform
        
        assert self.name in self.names.keys()
        super(PowerGrid, self).__init__(root, transform, pre_transform, pre_filter)
        print(self.processed_paths[0])
        self.load(self.processed_paths[0])

    @property
    def raw_dir(self):
        """Folder with the raw .mat files."""
        return osp.join(self.root, self.name, "raw")

    @property
    def processed_dir(self):
        """Folder with the processed data for this task."""
        if self.datatype.lower() == 'binary':
            return osp.join(self.root, self.name, "processed_b")
        if self.datatype.lower() == 'regression':
            return osp.join(self.root, self.name, "processed_r")
        if self.datatype.lower() == 'multiclass':
            return osp.join(self.root, self.name, "processed_m")

    @property
    def raw_file_names(self):
        """Raw files needed to build the dataset."""
        return ['Bf.mat',
                'blist.mat',
                'Ef.mat',
                "exp.mat",
                'of_bi.mat',
                'of_mc.mat',
                'of_reg.mat']

    @property
    def processed_file_names(self):
        """Name of the processed file."""
        return 'data.pt'

	
    def download(self):
        """Nothing to download: the raw files must already be in place."""
        path = self.raw_path


    def process(self):
        """Build one graph per outage with node and edge features, label and explanation mask."""
        def th_delete(tensor, indices):
            """Delete rows of a tensor by index."""
            mask = torch.ones(tensor.size(), dtype=torch.bool)
            mask[indices] = False
            return tensor[mask]

        # Load the raw MATLAB files: line list, labels, features, explanations
        path = os.path.join(self.raw_dir, 'blist.mat')
        edge_order = mat73.loadmat(path)
        edge_order = torch.tensor(edge_order["bList"] - 1)
        path = os.path.join(self.raw_dir, 'of_bi.mat')
        of_bi = mat73.loadmat(path)
        path = os.path.join(self.raw_dir, 'of_reg.mat')
        of_reg = mat73.loadmat(path)
        path = os.path.join(self.raw_dir, 'of_mc.mat')
        of_mc = mat73.loadmat(path)
        path = os.path.join(self.raw_dir, 'Bf.mat')
        node_f = mat73.loadmat(path)
        path = os.path.join(self.raw_dir, 'Ef.mat')
        edge_f = mat73.loadmat(path)
        path = os.path.join(self.raw_dir, "exp.mat")
        exp = mat73.loadmat(path)

        node_f = node_f['B_f_tot']
        edge_f = edge_f['E_f_post']
        of_bi = of_bi['output_features']
        of_mc = of_mc['category']
        of_reg = of_reg['dns_MW']
        exp_mask = exp["explainations"]

        data_list = []
        adj_list = []
        max_num_nodes = 0
        index = 0
        # One graph per (operating condition, outage list)
        for i in range(len(node_f)):
            x = torch.tensor(node_f[i][0], dtype=torch.float32).reshape([-1, 3]).to(device)
            f = torch.tensor(edge_f[i][0], dtype=torch.float32)
            # Explanation mask: 1 for lines that tripped in the cascade
            e_mask = torch.zeros(len(edge_f[i][0]), 1)
            if exp_mask[i][0] is None:
                e_mask = e_mask
            else:
                e_mask[exp_mask[i][0].astype('int')-1] = 1
            # Drop the lines of the initial outage (all-zero features)
            cont = [j for j in range(len(f)) if np.all(np.array(f[j])) == 0]
            e_mask_post = th_delete(e_mask, cont)
            e_mask_post = torch.cat((e_mask_post, e_mask_post), 0).to(device)
            f_tot = th_delete(f, cont).reshape([-1, 4]).type(torch.float32)
            f_totw = torch.cat((f_tot, f_tot), 0).to(device)
            edge_iw = th_delete(edge_order, cont).reshape(-1, 2).type(torch.long)
            # Store every line in both directions
            edge_iwr = torch.fliplr(edge_iw)
            edge_iw = torch.cat((edge_iw, edge_iwr), 0)
            edge_iw = edge_iw.t().contiguous().to(device)

            # Label for the chosen task
            data_type = self.datatype.lower()
            if self.datatype.lower() == 'binary':
                ydata = torch.tensor(of_bi[i][0], dtype=torch.float, device=device).view(1, -1)
            if self.datatype.lower() == 'regression':
                ydata = torch.tensor(of_reg[i], dtype=torch.float, device=device).view(1, -1)
            if self.datatype.lower() == 'multiclass':
                ydata = torch.tensor(np.argmax(of_mc[i][0]), dtype=torch.float, device=device).view(1, -1)

            data = Data(x=x, edge_index=edge_iw, edge_attr=f_totw, y=ydata.to(torch.float), edge_mask=e_mask_post, idx=index)
            data_list.append(data)
            if self.pre_filter is not None and not self.pre_filter(data):
                continue


        self.save(data_list, self.processed_paths[0])


