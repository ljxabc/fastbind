import torch
import numpy as np

input1 = torch.tensor(np.arange(512).reshape([1,1,4,4,32]))
input2 = torch.tensor(np.arange(512).reshape([1,1,4,4,32]))

res1 = torch.einsum('biqhc,bikhc->bihqk', input1, input2)

r_input1 = torch.unsqueeze(input1,-1).permute(0,1,3,2,5,4).reshape([input1.size(0)*input1.size(1)*input1.size(2),input1.size(3),input1.size(4)])
r_input2 = torch.unsqueeze(input2,-1).permute(0,1,3,5,2,4).permute(0,1,2,5,4,3).reshape([input2.size(0)*input2.size(1)*input2.size(2),input2.size(4),input2.size(3)])

# print(r_input1.shape)
# print(r_input2.shape)
res2 = torch.bmm(r_input1,r_input2)
print(res1)
print(res2)
