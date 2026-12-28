# Physics-Informed-Neural-Networks-for-AC-Optimal-Power-Flow
This repository contains the code for Physics-Informed Neural Network for AC Optimal Power Flow applications and the worst case guarantees
When publishing results based on this data/code, please cite: R. Nellikkath and S. Chatzivasileiadis "Physics-Informed Neural Networks for AC Optimal Power Flow", 2021. Available online: https://arxiv.org/abs/2107.00465

Author: Rahul Nellikkath E-mail: rnelli@elektro.dtu.dk

This code is distributed WITHOUT ANY WARRANTY, without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

This code requires the following:

Python with the PyTorch and PyTorch Geometric dependencies installed:
`pip install -r requirements.txt`
Matlab (R2018b) or above
YALMIP (https://yalmip.github.io/download/)
Gurobi (Gurobi V9.1.2, https://www.gurobi.com/)
MATPOWER (matpower7.1, https://matpower.org/)
The data for the test cases are reproduced from the IEEE PES Power Grid Library - Optimal Power Flow - v19.05 (https://github.com/power-grid-lib/pglib-opf)

To recreate the training results, run `python run_system_identification.py`
from the repository root. The PyTorch Geometric model trains on the supplied CSV
data and stores model weights and CSV parameter exports under
`Test_output/<n_bus>/`.
