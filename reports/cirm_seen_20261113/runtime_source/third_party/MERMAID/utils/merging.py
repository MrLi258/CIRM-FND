import torch
import copy

# See: https://github.com/prateeky2806/ties-merging/tree/main

def state_dict_to_vector(state_dict, remove_keys=tuple()):
    shared_state_dict = copy.deepcopy(state_dict)
    for key in remove_keys:
        if key in shared_state_dict:
            del shared_state_dict[key]
    sorted_shared_state_dict = dict(sorted(shared_state_dict.items()))
    return torch.nn.utils.parameters_to_vector(
        [value.reshape(-1) for key, value in sorted_shared_state_dict.items()]
    )


def vector_to_state_dict(vector, state_dict, remove_keys=tuple()):
    # create a reference dict to define the order of the vector
    reference_dict = copy.deepcopy(state_dict)
    for key in remove_keys:
        if key in reference_dict:
            del reference_dict[key]
    sorted_reference_dict = dict(sorted(reference_dict.items()))

    # create a shared state dict using the refence dict
    torch.nn.utils.vector_to_parameters(vector, sorted_reference_dict.values())

    return sorted_reference_dict


## TIES MERGING UTILS

def topk_values_mask(M, K=0.7, return_mask=False):
    if K > 1:
        K /= 100

    original_shape = M.shape
    if M.dim() == 1:
        M = M.unsqueeze(0)

    n, d = M.shape
    k = int(d * K)
    k = d - k  # Keep top k elements instead of bottom k elements

    # Find the k-th smallest element by magnitude for each row
    kth_values, _ = M.abs().kthvalue(k, dim=1, keepdim=True)
    # Create a mask tensor with True for the top k elements in each row
    mask = M.abs() >= kth_values
    final_mask = mask.squeeze() if original_shape == M.squeeze().shape else mask

    if return_mask:
        return M * final_mask, final_mask.float().mean(dim=1), final_mask
    return M * final_mask, final_mask.float().mean(dim=1)


def resolve_zero_signs(sign_to_mult, method="majority"):
    majority_sign = torch.sign(sign_to_mult.sum())

    if method == "majority":
        sign_to_mult[sign_to_mult == 0] = majority_sign
    elif method == "minority":
        sign_to_mult[sign_to_mult == 0] = -1 * majority_sign
    return sign_to_mult


def resolve_sign(x):
    sign_to_mult = torch.sign(x.sum(dim=0))
    sign_to_mult = resolve_zero_signs(sign_to_mult, "majority")
    return sign_to_mult


def disjoint_merge(x, merge_func, sign_to_mult):
    merge_func = merge_func.split("-")[-1]

    # If sign is provided then we select the corresponding entries and aggregate.
    if sign_to_mult is not None:
        rows_to_keep = torch.where(
            sign_to_mult.unsqueeze(0) > 0, x > 0, x < 0
        )
        selected_entries = x * rows_to_keep
    # Else we select all non-zero entries and aggregate.
    else:
        rows_to_keep = x != 0
        selected_entries = x * rows_to_keep

    if merge_func == "mean":
        non_zero_counts = (selected_entries != 0).sum(dim=0).float()
        disjoint_aggs = torch.sum(selected_entries, dim=0) / torch.clamp(
            non_zero_counts, min=1
        )
    elif merge_func == "sum":
        disjoint_aggs = torch.sum(selected_entries, dim=0)
    elif merge_func == "max":
        disjoint_aggs = selected_entries.abs().max(dim=0)[0]
        disjoint_aggs *= sign_to_mult
    else:
        raise ValueError(f"Merge method {merge_func} is not defined.")

    return disjoint_aggs


def ties_merging(
        flat_task_checks,
        reset_thresh=None,
        merge_func="",
):
    all_checks = flat_task_checks.clone()
    updated_checks, *_ = topk_values_mask(
        all_checks, K=reset_thresh, return_mask=False
    )
    print(f"RESOLVING SIGN")
    final_signs = resolve_sign(updated_checks)
    assert final_signs is not None

    print(f"Disjoint AGGREGATION: {merge_func}")
    merged_tv = disjoint_merge(updated_checks, merge_func, final_signs)

    return merged_tv


def get_models(model, model_to_check_list, K=50, merge_func="dis-mean", _lambda=1):
    ft_checks = model_to_check_list
    ptm_check = model

    print(f"Flattening out Checkpoints")
    flat_ft = torch.vstack(
        [state_dict_to_vector(check) for check in ft_checks]
    )
    flat_ptm = state_dict_to_vector(ptm_check)

    # Creating Task vectors
    tv_flat_checks = flat_ft - flat_ptm

    # return merged flat task vector
    merged_tv = ties_merging(
        tv_flat_checks,
        reset_thresh=K,
        merge_func=merge_func,
    )

    # add back the PTM to the flat merged task vector
    merged_check = flat_ptm + _lambda * merged_tv

    # convert the flat merged checkpoint to a state dict
    merged_state_dict = vector_to_state_dict(
        merged_check, ptm_check
    )

    return merged_state_dict


def get_models_v2(model, model_to_check_list, K=50, merge_func="dis-mean", _lambda=1):
    ft_checks = [model] + model_to_check_list
    ptm_check = model

    print(f"Flattening out Checkpoints")
    flat_ft = torch.vstack(
        [state_dict_to_vector(check) for check in ft_checks]
    )
    # flat_ptm = state_dict_to_vector(ptm_check)

    # Creating Task vectors
    tv_flat_checks = flat_ft  # - flat_ptm

    # return merged flat task vector
    merged_tv = ties_merging(
        tv_flat_checks,
        reset_thresh=K,
        merge_func=merge_func,
    )

    # add back the PTM to the flat merged task vector
    # merged_check = flat_ptm + _lambda * merged_tv

    # convert the flat merged checkpoint to a state dict
    merged_state_dict = vector_to_state_dict(
        merged_tv, ptm_check
    )

    return merged_state_dict