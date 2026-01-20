import torch
import torch.nn as nn
from einops import rearrange
import mat5d_transpose_reshape
import qkv_triangle_attention
import fused_softmax
from deepspeed.ops.deepspeed4science import DS4Sci_EvoformerAttention

class Mol2Pair(nn.Module):
    def __init__(self, pair_dim, hidden_dim):
        super().__init__()
        self.layernorm = nn.LayerNorm(pair_dim)
        self.layernorm_hidden = nn.LayerNorm(hidden_dim)
        
        self.gate_linear1 = nn.Linear(pair_dim, hidden_dim)
        self.gate_linear2 = nn.Linear(pair_dim, hidden_dim)
        self.linear1 = nn.Linear(pair_dim, hidden_dim)
        self.linear2 = nn.Linear(pair_dim, hidden_dim)
        
        self.end_gate = nn.Linear(pair_dim, pair_dim)
        self.liner_after_sum = nn.Linear(hidden_dim, pair_dim)
        
    def forward(self, z, z_mask, pocket_pair, mol_pair):
        z_mask = z_mask.unsqueeze(-1)
        z = self.layernorm(z) #z of shape B * L * L * D
    
        pocket_pair = self.layernorm(pocket_pair)
        mol_pair = self.layernorm(mol_pair)
        
        
        ab1 = self.gate_linear1(z).sigmoid() * self.linear1(z) * z_mask
        ab2 = self.gate_linear2(z).sigmoid() * self.linear2(z) * z_mask
        pocket_pair = self.gate_linear2(pocket_pair).sigmoid() * self.linear2(pocket_pair)
        mol_pair = self.gate_linear1(mol_pair).sigmoid() * self.linear1(mol_pair)

        block1 = torch.einsum("bikc,bkjc->bijc", pocket_pair, ab1)
        block2 = torch.einsum("bikc,bjkc->bijc", ab2, mol_pair)
        z = self.end_gate(z).sigmoid() * self.liner_after_sum(self.layernorm_hidden(block1+block2)) * z_mask
    
        return z


class PairAxisAttention(nn.Module):
   
    def __init__(self, pair_dim=128, attention_head_size=32, num_attention_heads=4, row_attn=True):
        super().__init__()
        self.row_attn = row_attn
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = attention_head_size
        self.all_head_size = self.num_attention_heads * self.attention_head_size
       

        self.layernorm = nn.LayerNorm(pair_dim)

        self.linear_q = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_k = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_v = nn.Linear(pair_dim, self.all_head_size, bias=False)

        self.g = nn.Linear(pair_dim, self.all_head_size)
        self.final_linear = nn.Linear(self.all_head_size, pair_dim)

    def reshape_last_dim(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, z, z_mask):
        if not self.row_attn:
            z = z.transpose(1, 2)
            z_mask = z_mask.transpose(1, 2)
        
        z = self.layernorm(z)
        p_length = z.shape[1]
        batch_n = z.shape[0]
        
        z_mask_i = z_mask.view((batch_n, p_length, 1, 1, -1))
        attention_mask_i = (1e9 * (z_mask_i.float() - 1.))
        
        q = self.reshape_last_dim(self.linear_q(z)) * (self.attention_head_size**(-0.5))
        k = self.reshape_last_dim(self.linear_k(z))
        v = self.reshape_last_dim(self.linear_v(z))
        weights = torch.einsum('biqhc,bikhc->bihqk', q, k) + attention_mask_i
        
        weights = nn.Softmax(dim=-1)(weights)
       
        weighted_avg = torch.einsum('bihqk,bikhc->biqhc', weights, v)
        z = self.reshape_last_dim(self.g(z)).sigmoid() * weighted_avg
        
        new_output_shape = z.size()[:-2] + (self.all_head_size,)
        z = z.view(*new_output_shape)

        z = self.final_linear(z) * z_mask.unsqueeze(-1)
        
        if not self.row_attn:
            z = z.transpose(1, 2)
        return z


class PairAxisAttention_new_new_new(nn.Module):
   
    def __init__(self, pair_dim=128, attention_head_size=32, num_attention_heads=4, row_attn=True):
        super().__init__()
        self.row_attn = row_attn
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = attention_head_size
        self.all_head_size = self.num_attention_heads * self.attention_head_size
       

        self.layernorm = nn.LayerNorm(pair_dim)

        self.linear_q = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_k = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_v = nn.Linear(pair_dim, self.all_head_size, bias=False)

        self.g = nn.Linear(pair_dim, self.all_head_size)
        self.final_linear = nn.Linear(self.all_head_size, pair_dim)

    def reshape_last_dim(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x

    def forward(self, z, z_mask):
        # print(z.shape)
        if not self.row_attn:
            z = z.transpose(1, 2)
            z_mask = z_mask.transpose(1, 2)
        
        z = self.layernorm(z)
        p_length = z.shape[1]
        batch_n = z.shape[0]
        
        z_mask_i = z_mask.view((batch_n, p_length, 1, 1, -1))
        attention_mask_i = (1e9 * (z_mask_i.float() - 1.))

        q = self.reshape_last_dim(self.linear_q(z)) * (self.attention_head_size**(-0.5))
        k = self.reshape_last_dim(self.linear_k(z))
        v = self.reshape_last_dim(self.linear_v(z))
        # print(q.shape)
        
        weights_1 = torch.einsum('biqhc,bikhc->bihqk', q, k) + attention_mask_i
        weights_1 = nn.Softmax(dim=-1)(weights_1)
        weighted_avg_1 = torch.einsum('bihqk,bikhc->biqhc', weights_1, v)
        z_1 = self.reshape_last_dim(self.g(z)).sigmoid() * weighted_avg_1
        
        weights_2 = torch.einsum('biqhc,bikhc->bihqk', q.transpose(1, 2), k.transpose(1, 2)) + attention_mask_i.transpose(1, 4)
        weights_2 = nn.Softmax(dim=-1)(weights_2)
        weighted_avg_2 = torch.einsum('bihqk,bikhc->biqhc', weights_2, v.transpose(1, 2))
        z_2 = self.reshape_last_dim(self.g(z.transpose(1,2))).sigmoid() * weighted_avg_2
        
        z = z_1 + z_2.transpose(1,2)

        new_output_shape = z.size()[:-2] + (self.all_head_size,)
        z = z.view(*new_output_shape)

        z = self.final_linear(z) * z_mask.unsqueeze(-1)
        
        if not self.row_attn:
            z = z.transpose(1, 2)
        return z


class MolTriangleUpdate(nn.Module):
    def __init__(self, pair_dim, hidden_dim):
        super().__init__()
        
        self.layernorm = nn.LayerNorm(pair_dim)
        self.layernorm_hidden = nn.LayerNorm(hidden_dim)
        
        self.gate_linear1 = nn.Linear(pair_dim, hidden_dim)
        self.gate_linear2 = nn.Linear(pair_dim, hidden_dim)
        self.linear1 = nn.Linear(pair_dim, hidden_dim)
        self.linear2 = nn.Linear(pair_dim, hidden_dim)
        
        self.end_gate = nn.Linear(pair_dim, pair_dim)
        self.liner_after_sum = nn.Linear(hidden_dim, pair_dim)
        
    def forward(self, z, z_mask):
        z_mask = z_mask.unsqueeze(-1)
        z = self.layernorm(z) #z of shape B * L * L * D
        
        ab1 = self.gate_linear1(z).sigmoid() * self.linear1(z) * z_mask
        ab2 = self.gate_linear2(z).sigmoid() * self.linear2(z) * z_mask #ab1、ab2 of shape [B*L*L*D]

        block = torch.einsum("bikc,bjkc->bijc", ab1, ab2) + torch.einsum("bkic,bkjc->bijc", ab1, ab2)

        # new_ab1 = mat5d_transpose_reshape.triangle_reshapev0(ab1, ab1.transpose(1, 2))
        # new_ab2 = mat5d_transpose_reshape.triangle_reshapev1(ab2, ab2.transpose(1, 2))
        # block = torch.einsum("bikc, ", new_ab1, new_ab2)

        # ab_1 = torch.cat((ab1, ab1.transpose(1, 2)), dim=-2)
        # ab_2 = torch.cat((ab2, ab2.transpose(1, 2)), dim=-2)
        # block = torch.einsum("bikc,bjkc->bijc", ab_1, ab_2)

        z = self.end_gate(z).sigmoid() * self.liner_after_sum(self.layernorm_hidden(block)) * z_mask 

        return z

class SpMolTriangleAttention(nn.Module):
   
    def __init__(self, pair_dim=128, attention_head_size=32, num_attention_heads=4):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = attention_head_size
        self.all_head_size = self.num_attention_heads * self.attention_head_size
       

        self.layernorm = nn.LayerNorm(pair_dim)

        self.linear_q = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_k = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_v = nn.Linear(pair_dim, self.all_head_size, bias=False)
        
        self.attn_bias = nn.Linear(pair_dim, self.num_attention_heads, bias=False)

        self.g = nn.Linear(pair_dim, self.all_head_size)
        self.final_linear = nn.Linear(self.all_head_size, pair_dim)

    def reshape_last_dim(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        # print(new_x_shape)
        x = x.view(*new_x_shape)
        return x

    def forward(self, z, z_mask):
        p_length = z.shape[1]
        batch_n = z.shape[0]
        z_mask_i = z_mask.view((batch_n, p_length, 1, 1, -1))
        attention_mask_i = (1e9 * (z_mask_i.float() - 1.))

        z = self.layernorm(z)
        q = self.reshape_last_dim(self.linear_q(z))
        k = self.reshape_last_dim(self.linear_k(z))
        v = self.reshape_last_dim(self.linear_v(z))
        q = q * (self.attention_head_size**(-0.5))

        attn_bias = self.attn_bias(z).permute(0, 3, 1, 2).unsqueeze(-4).contiguous()
        fuse_attn_bias = attn_bias + attn_bias.transpose(-1, -2).contiguous()

        if (q.shape[1] < 128):
            weights_1 = torch.einsum('biqhc,bikhc->bihqk', q, k) + attn_bias
            weights_2 = torch.einsum('biqhc,bikhc->bihqk', q.transpose(1, 2), k.transpose(1, 2)) + attn_bias.transpose(-1, -2)        
            weights = weights_1 + weights_2 + attention_mask_i
            weights = nn.Softmax(dim=-1)(weights)
            weighted_avg = torch.einsum('bihqk,bikhc->biqhc', weights, v + v.transpose(1, 2))
            z = self.reshape_last_dim(self.g(z)).sigmoid() * weighted_avg
        else:
            mix_q = mat5d_transpose_reshape.qk_reshape(q, q.transpose(1, 2))
            mix_k = mat5d_transpose_reshape.qk_reshape(k, k.transpose(1, 2))
            mix_v = (v + v.transpose(1, 2)).permute(0, 1, 3, 2, 4).contiguous()
            weighted_avg = qkv_triangle_attention.fused_QKV_Bias_Mask_v1(mix_q, mix_k, mix_v, fuse_attn_bias, z_mask_i)
            z = self.reshape_last_dim(self.g(z)).sigmoid() * (weighted_avg.transpose(0, 1, 3, 2, 4))

        new_output_shape = z.size()[:-2] + (self.all_head_size,)
        z = z.view(*new_output_shape)

        z = self.final_linear(z) * z_mask.unsqueeze(-1)
        
        return z

class MolTriangleAttention(nn.Module):
   
    def __init__(self, pair_dim=128, attention_head_size=32, num_attention_heads=4):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = attention_head_size
        self.all_head_size = self.num_attention_heads * self.attention_head_size
       

        self.layernorm = nn.LayerNorm(pair_dim)

        self.linear_q = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_k = nn.Linear(pair_dim, self.all_head_size, bias=False)
        self.linear_v = nn.Linear(pair_dim, self.all_head_size, bias=False)
        
        self.attn_bias = nn.Linear(pair_dim, self.num_attention_heads, bias=False)

        self.g = nn.Linear(pair_dim, self.all_head_size)
        self.final_linear = nn.Linear(self.all_head_size, pair_dim)

    def reshape_last_dim(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        # print(new_x_shape)
        x = x.view(*new_x_shape)
        return x

    def forward(self, z, z_mask):
        p_length = z.shape[1]
        batch_n = z.shape[0]
        z_mask_i = z_mask.view((batch_n, p_length, 1, 1, -1))
        attention_mask_i = (1e9 * (z_mask_i.float() - 1.))

        z = self.layernorm(z)
        q = self.reshape_last_dim(self.linear_q(z))
        k = self.reshape_last_dim(self.linear_k(z))
        v = self.reshape_last_dim(self.linear_v(z))
        q = q * (self.attention_head_size**(-0.5))

        attn_bias = self.attn_bias(z).permute(0, 3, 1, 2).unsqueeze(-4).contiguous()
        fuse_attn_bias = attn_bias + attn_bias.transpose(-1, -2).contiguous()
        
        
        # if (q.shape[1] % 64 == 0):
        #     mix_q = mat5d_transpose_reshape.qk_reshape(q, q.transpose(1, 2))
        #     mix_k = mat5d_transpose_reshape.qk_reshape(k, k.transpose(1, 2))
        #     mix_v = (v + v.transpose(1, 2)).permute(0, 1, 3, 2, 4).contiguous()
        #     weighted_avg = qkv_triangle_attention.fused_QKV_Bias_Mask_v1(mix_q, mix_k, mix_v, fuse_attn_bias, z_mask_i)
        #     z = self.reshape_last_dim(self.g(z)).sigmoid() * (weighted_avg.transpose(2, 3))
        # else:
        #     weights_1 = torch.einsum('biqhc,bikhc->bihqk', q, k) + attn_bias
        #     weights_2 = torch.einsum('biqhc,bikhc->bihqk', q.transpose(1, 2), k.transpose(1, 2)) + attn_bias.transpose(-1, -2)        
        #     weights = weights_1 + weights_2 + attention_mask_i
        #     weights = nn.Softmax(dim=-1)(weights)
        #     weighted_avg = torch.einsum('bihqk,bikhc->biqhc', weights, v + v.transpose(1, 2))
        #     z = self.reshape_last_dim(self.g(z)).sigmoid() * weighted_avg

        weights_1 = torch.einsum('biqhc,bikhc->bihqk', q, k) + attn_bias
        weights_2 = torch.einsum('biqhc,bikhc->bihqk', q.transpose(1, 2), k.transpose(1, 2)) + attn_bias.transpose(-1, -2)        
        weights = weights_1 + weights_2 + attention_mask_i
        weights = nn.Softmax(dim=-1)(weights)
        weighted_avg = torch.einsum('bihqk,bikhc->biqhc', weights, v + v.transpose(1, 2))
        z = self.reshape_last_dim(self.g(z)).sigmoid() * weighted_avg

        # if q.shape[-3] <= 16:
        #     weights_1 = torch.einsum('biqhc,bikhc->bihqk', q, k) + attn_bias
        #     weights_2 = torch.einsum('biqhc,bikhc->bihqk', q.transpose(1, 2), k.transpose(1, 2)) + attn_bias.transpose(-1, -2)        
        #     weights = weights_1 + weights_2 + attention_mask_i
        #     weights = nn.Softmax(dim=-1)(weights)
        #     weighted_avg = torch.einsum('bihqk,bikhc->biqhc', weights, v + v.transpose(1, 2))
        #     z = self.reshape_last_dim(self.g(z)).sigmoid() * weighted_avg
        # else:
        #     fused_q = torch.cat((q, q.transpose(1, 2)), dim = -1).contiguous()
        #     fused_k = torch.cat((k, k.transpose(1, 2)), dim = -1).contiguous()
        #     fused_v = torch.cat((v + v.transpose(1, 2), v + v.transpose(1, 2)), dim = -1).contiguous()
        #     weighted_avg = DS4Sci_EvoformerAttention(fused_q, fused_k, fused_v, [attention_mask_i,fuse_attn_bias])[:,:,:,:,:32]
        #     z = self.reshape_last_dim(self.g(z)).sigmoid() * weighted_avg

        # weights_1 = torch.einsum('biqhc,bikhc->bihqk', q, k)
        # weights_2 = torch.einsum('biqhc,bikhc->bihqk', q.transpose(1, 2), k.transpose(1, 2))        
        # weights = weights_1 + weights_2
        # weights = fused_softmax.fused_bias_mask_forward_0(weights, fuse_attn_bias, attention_mask_i)
        # weighted_avg = torch.einsum('bihqk,bikhc->biqhc', weights, v + v.transpose(1, 2))
        # # print(weighted_avg.shape)
        # z = self.reshape_last_dim(self.g(z)).sigmoid() * weighted_avg

        new_output_shape = z.size()[:-2] + (self.all_head_size,)
        z = z.view(*new_output_shape)
        z = self.final_linear(z) * z_mask.unsqueeze(-1)
        
        return z

class Transition(nn.Module):
    def __init__(self, embedding_channels=256, n=2):
        super().__init__()
        self.layernorm = nn.LayerNorm(embedding_channels)
        self.linear1 = nn.Linear(embedding_channels, n*embedding_channels)
        self.linear2 = nn.Linear(n*embedding_channels, embedding_channels)
    def forward(self, z):
        z = self.layernorm(z)
        z = self.linear2((self.linear1(z)).relu())
        return z


class PairUpdate(nn.Module):
    def __init__(self, pair_dim, hidden_dim, attn_size, attn_heads, drop_ratio):
        super().__init__()
        self.triangle_update = Mol2Pair(pair_dim, hidden_dim) 
        self.rowwise_attn = PairAxisAttention_new_new_new(pair_dim, attn_size, attn_heads) 
        self.dropout = nn.Dropout2d(p=drop_ratio)
        self.transition = Transition(pair_dim, n=2)
    def forward(self, z, z_mask, pocket_pair, mol_pair):
        z = z + self.dropout(self.triangle_update(z, z_mask, pocket_pair, mol_pair))
        z = z + self.dropout(self.rowwise_attn(z, z_mask))
        z = self.transition(z)
        return z
        
        
class Pair2mol(nn.Module):
    def __init__(self, pair_dim, hidden_dim, attn_size, attn_heads, dropout=0.2, pocket=True):
        super().__init__()
        self.pocket = pocket
        self.norm_z = nn.LayerNorm(pair_dim)
        self.drop_ratio = dropout
        self.dropout = nn.Dropout2d(p=self.drop_ratio)
        
        self.gate_linear1 = nn.Linear(pair_dim, hidden_dim)
        self.linear1 = nn.Linear(pair_dim, hidden_dim)

        self.update_norm = nn.LayerNorm(hidden_dim)
        self.update_linear = nn.Linear(hidden_dim, pair_dim)
        self.gate_mol_pair = nn.Linear(pair_dim, pair_dim)
        
        self.triangle_update = MolTriangleUpdate(pair_dim, pair_dim)
        self.triangle_attn = MolTriangleAttention(pair_dim, attn_size, attn_heads)
        self.transition = Transition(pair_dim, n=2)
        
        
    def forward(self, mol_pair, mol_mask, z, z_mask):
        z_mask = z_mask.unsqueeze(-1)
        z = self.norm_z(z)
        #z=B*M*N*D, z_mask=B*M*N*1
        z = self.gate_linear1(z).sigmoid() * self.linear1(z) * z_mask
        
        if not self.pocket:
            scaling_factor=z_mask[:,:,0,0].sum(dim=1,keepdims=True).unsqueeze(-1).unsqueeze(-1)
            z_for_mol = torch.einsum("bmik,bmjk->bijk", z, z)/torch.sqrt(scaling_factor)
        else:
            scaling_factor=z_mask[:,0,:,0].sum(dim=1,keepdims=True).unsqueeze(-1).unsqueeze(-1)
            z_for_mol = torch.einsum("bimk,bjmk->bijk", z, z)/torch.sqrt(scaling_factor)
        
        del z
        z_for_mol = self.gate_mol_pair(mol_pair).sigmoid() * self.update_linear(self.update_norm(z_for_mol))
        mol_pair = mol_pair + self.dropout(z_for_mol)
        
        del z_for_mol
        mol_pair = mol_pair + self.dropout(self.triangle_update(mol_pair, mol_mask))
        mol_pair = mol_pair + self.dropout(self.triangle_attn(mol_pair, mol_mask))
        mol_pair = self.transition(mol_pair)
        
        return mol_pair