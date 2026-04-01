import inspect
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass(frozen=True)
class ParameterPolicy:
    name: str
    label: str
    optimizer_type: str
    lr_scale: float = 1.0
    weight_decay_scale: float = 1.0
    use_weight_decay: bool = True
    cautious_weight_decay: bool = False

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None): 
        loss = None if closure is None else closure() 
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            for p in group["params"]: 
                if p.grad is None:
                    continue

                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or initial value. 
                grad = p.grad.data # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place. 
                state["t"] = t + 1 # Increment iteration number.
        
        return loss


class AdamW(torch.optim.Optimizer):
    def __init__(
        self, 
        params, 
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if betas[0] < 0:
            raise ValueError(f"Invalid beta 1: {betas[0]}")
        if betas[1] < 0:
            raise ValueError(f"Invalid beta 2: {betas[1]}")
        if eps < 0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "base_weight_decay": weight_decay,
            "cautious_weight_decay": False,
            "lr_scale": 1.0,
        }
        super().__init__(params, defaults)

        for group in self.param_groups:
            for p in group["params"]: 
                state_info = {
                    "m": torch.zeros_like(p.data),
                    "v": torch.zeros_like(p.data),
                }
                self.state[p].update(state_info)

    def step(self, closure: Optional[Callable] = None): 
        loss = None if closure is None else closure() 
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            betas = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            cautious_weight_decay = group.get("cautious_weight_decay", False)
            for p in group["params"]: 
                if p.grad is None:
                    continue

                state = self.state[p] # Get state associated with p.
                t = state.get("t", 1) # Get iteration number from the state, or initial value. 
                m = state["m"]
                v = state["v"]
                grad = p.grad.data # Get the gradient of loss with respect to p.

                m = betas[0] * m + (1 - betas[0]) * grad
                v = betas[1] * v + (1 - betas[1]) * grad**2
                alpha = lr * math.sqrt(1 - betas[1]**t) / (1 - betas[0]**t)
                update_direction = m / (torch.sqrt(v) + eps)

                _apply_weight_decay(
                    p.data,
                    lr=lr,
                    weight_decay=weight_decay,
                    update=update_direction,
                    cautious=cautious_weight_decay,
                )
                p.data -= alpha * update_direction # Update weight tensor in-place. 
                state["t"] = t + 1 # Increment iteration number.
                state["m"] = m
                state["v"] = v
        
        return loss
    

class CosineAnnealingLR:
    def __init__(
        self, 
        max_learning_rate: float,
        min_learning_rate: float,
        warmup_iters: int,
        cosine_cycle_iters: int,
    ):
        self.max_learning_rate = max_learning_rate
        self.min_learning_rate = min_learning_rate
        self.warmup_iters = warmup_iters
        self.cosine_cycle_iters = cosine_cycle_iters
    
    def get_lr(self, it: int):
        if self.warmup_iters > 0 and it <= self.warmup_iters:
            return self.max_learning_rate * it / self.warmup_iters
        elif it <= self.cosine_cycle_iters:
            if self.cosine_cycle_iters <= self.warmup_iters:
                return self.min_learning_rate
            lr = self.min_learning_rate + 0.5 * (1 + math.cos(math.pi * (it - self.warmup_iters) / (self.cosine_cycle_iters - self.warmup_iters))) * (self.max_learning_rate - self.min_learning_rate)
            return lr
        else:
            return self.min_learning_rate
        

def clip_gradients(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6):
    grad_norm = global_grad_norm(parameters)

    if grad_norm >= max_l2_norm:
        for p in parameters:
            if p.grad is None:
                continue
            p.grad.data *= max_l2_norm / (grad_norm + eps)


def global_grad_norm(parameters: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    grad_norm = None
    for p in parameters:
        if p.grad is None:
            continue
        grad_component = torch.sum(p.grad.data**2)
        grad_norm = grad_component if grad_norm is None else grad_norm + grad_component
    if grad_norm is None:
        return torch.tensor(0.0)
    return torch.sqrt(grad_norm)


def _apply_weight_decay(
    param: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    update: torch.Tensor | None = None,
    cautious: bool = False,
) -> None:
    if weight_decay == 0:
        return
    if not cautious or update is None:
        param.mul_(1 - lr * weight_decay)
        return
    decay_mask = (update.to(dtype=param.dtype) * param >= 0).to(dtype=param.dtype)
    param.add_(param * decay_mask, alpha=-lr * weight_decay)


def split_weight_decay_params(
    module: torch.nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        policy = _build_parameter_policy(
            module,
            name,
            param,
            optimizer_name="adamw",
            cautious_weight_decay=False,
        )
        if policy.use_weight_decay:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    return decay_params, no_decay_params


def split_muon_params(
    module: torch.nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    muon_params: list[torch.nn.Parameter] = []
    adam_decay_params: list[torch.nn.Parameter] = []
    adam_no_decay_params: list[torch.nn.Parameter] = []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        policy = _build_parameter_policy(
            module,
            name,
            param,
            optimizer_name="muon",
            cautious_weight_decay=False,
        )
        if policy.optimizer_type == "muon":
            muon_params.append(param)
        elif policy.use_weight_decay:
            adam_decay_params.append(param)
        else:
            adam_no_decay_params.append(param)
    return muon_params, adam_decay_params, adam_no_decay_params


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if lr <= 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0 <= momentum < 1:
            raise ValueError(f"Invalid momentum: {momentum}")
        if ns_steps <= 0:
            raise ValueError(f"ns_steps must be positive, got {ns_steps}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")

        defaults = {
            "lr": lr,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "eps": eps,
            "weight_decay": weight_decay,
            "base_weight_decay": weight_decay,
            "cautious_weight_decay": False,
            "lr_scale": 1.0,
        }
        super().__init__(params, defaults)
        self._validate_param_shapes()

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            cautious_weight_decay = group.get("cautious_weight_decay", False)
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError("Muon only supports 2D parameters.")

                grad = p.grad
                state = self.state[p]
                momentum_buffer = state.get("momentum_buffer")
                if momentum_buffer is None:
                    momentum_buffer = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["momentum_buffer"] = momentum_buffer

                momentum_buffer.mul_(momentum).add_(grad)
                update = momentum_buffer
                if nesterov:
                    update = grad.add(momentum_buffer, alpha=momentum)
                update = _orthogonalize_update(update, ns_steps=ns_steps, eps=eps)

                _apply_weight_decay(
                    p,
                    lr=lr,
                    weight_decay=weight_decay,
                    update=update,
                    cautious=cautious_weight_decay,
                )
                p.add_(update.to(dtype=p.dtype), alpha=-lr)
        return loss

    def _validate_param_shapes(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError("Muon only supports 2D parameters.")


class MuonAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        muon_ns_steps: int = 5,
        muon_eps: float = 1e-8,
    ):
        if lr <= 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if betas[0] < 0 or betas[1] < 0:
            raise ValueError(f"Invalid betas: {betas}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        if not 0 <= muon_momentum < 1:
            raise ValueError(f"Invalid Muon momentum: {muon_momentum}")
        if muon_ns_steps <= 0:
            raise ValueError(f"muon_ns_steps must be positive, got {muon_ns_steps}")
        if muon_eps <= 0:
            raise ValueError(f"muon_eps must be positive, got {muon_eps}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "base_weight_decay": weight_decay,
            "optimizer_type": "adamw",
            "momentum": muon_momentum,
            "nesterov": muon_nesterov,
            "ns_steps": muon_ns_steps,
            "muon_eps": muon_eps,
            "cautious_weight_decay": False,
            "lr_scale": 1.0,
        }
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            optimizer_type = group.get("optimizer_type", "adamw")
            if optimizer_type == "muon":
                self._muon_step(group)
            elif optimizer_type == "adamw":
                self._adamw_step(group)
            else:
                raise ValueError(f"Unsupported optimizer_type {optimizer_type!r}.")
        return loss

    def _muon_step(self, group: dict[str, Any]) -> None:
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        momentum = group["momentum"]
        nesterov = group["nesterov"]
        ns_steps = group["ns_steps"]
        muon_eps = group["muon_eps"]
        cautious_weight_decay = group.get("cautious_weight_decay", False)
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.ndim != 2:
                raise ValueError("Muon parameter groups may only contain 2D parameters.")

            grad = p.grad
            state = self.state[p]
            momentum_buffer = state.get("momentum_buffer")
            if momentum_buffer is None:
                momentum_buffer = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["momentum_buffer"] = momentum_buffer

            momentum_buffer.mul_(momentum).add_(grad)
            update = momentum_buffer
            if nesterov:
                update = grad.add(momentum_buffer, alpha=momentum)
            update = _orthogonalize_update(update, ns_steps=ns_steps, eps=muon_eps)

            _apply_weight_decay(
                p,
                lr=lr,
                weight_decay=weight_decay,
                update=update,
                cautious=cautious_weight_decay,
            )
            p.add_(update.to(dtype=p.dtype), alpha=-lr)

    def _adamw_step(self, group: dict[str, Any]) -> None:
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        weight_decay = group["weight_decay"]
        cautious_weight_decay = group.get("cautious_weight_decay", False)
        for p in group["params"]:
            if p.grad is None:
                continue

            grad = p.grad
            state = self.state[p]
            step = state.get("step", 0) + 1
            exp_avg = state.get("exp_avg")
            exp_avg_sq = state.get("exp_avg_sq")
            if exp_avg is None:
                exp_avg = torch.zeros_like(p, memory_format=torch.preserve_format)
                exp_avg_sq = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["exp_avg"] = exp_avg
                state["exp_avg_sq"] = exp_avg_sq

            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

            bias_correction1 = 1 - beta1**step
            bias_correction2 = 1 - beta2**step
            denom = exp_avg_sq.sqrt() / math.sqrt(bias_correction2)
            denom.add_(eps)
            step_size = lr / bias_correction1
            update_direction = exp_avg / denom

            _apply_weight_decay(
                p,
                lr=lr,
                weight_decay=weight_decay,
                update=update_direction,
                cautious=cautious_weight_decay,
            )
            p.add_(update_direction, alpha=-step_size)
            state["step"] = step


def create_adamw_optimizer(
    module: torch.nn.Module,
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    device_type: str,
    use_fused: bool = True,
    cautious_weight_decay: bool = False,
) -> torch.optim.Optimizer:
    policy_table = build_parameter_policies(
        module,
        optimizer_name="adamw",
        cautious_weight_decay=cautious_weight_decay,
    )
    optim_groups = build_optimizer_param_groups(
        module,
        policy_table,
        lr=lr,
        weight_decay=weight_decay,
    )
    fused_supported = "fused" in inspect.signature(torch.optim.AdamW).parameters
    extra_args: dict[str, bool] = {}
    if not cautious_weight_decay:
        if use_fused and fused_supported and device_type == "cuda":
            extra_args["fused"] = True
        return torch.optim.AdamW(optim_groups, lr=lr, betas=betas, eps=eps, **extra_args)
    return AdamW(optim_groups, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)


def create_optimizer(
    module: torch.nn.Module,
    *,
    optimizer_name: str,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
    device_type: str,
    use_fused: bool = True,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_ns_steps: int = 5,
    muon_eps: float = 1e-8,
    cautious_weight_decay: bool = False,
) -> torch.optim.Optimizer:
    if optimizer_name == "adamw":
        return create_adamw_optimizer(
            module,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            device_type=device_type,
            use_fused=use_fused,
            cautious_weight_decay=cautious_weight_decay,
        )
    if optimizer_name != "muon":
        raise ValueError(f"Unsupported optimizer_name {optimizer_name!r}.")

    policy_table = build_parameter_policies(
        module,
        optimizer_name="muon",
        cautious_weight_decay=cautious_weight_decay,
    )
    optim_groups = build_optimizer_param_groups(
        module,
        policy_table,
        lr=lr,
        weight_decay=weight_decay,
    )
    return MuonAdamW(
        optim_groups,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        muon_momentum=muon_momentum,
        muon_nesterov=muon_nesterov,
        muon_ns_steps=muon_ns_steps,
        muon_eps=muon_eps,
    )


def build_parameter_policies(
    module: torch.nn.Module,
    *,
    optimizer_name: str,
    cautious_weight_decay: bool = False,
) -> dict[str, ParameterPolicy]:
    return {
        name: _build_parameter_policy(
            module,
            name,
            param,
            optimizer_name=optimizer_name,
            cautious_weight_decay=cautious_weight_decay,
        )
        for name, param in module.named_parameters()
        if param.requires_grad
    }


def build_optimizer_param_groups(
    module: torch.nn.Module,
    policy_table: dict[str, ParameterPolicy],
    *,
    lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        policy = policy_table[name]
        base_weight_decay = weight_decay * policy.weight_decay_scale if policy.use_weight_decay else 0.0
        group_key = (
            policy.optimizer_type,
            float(policy.lr_scale),
            float(base_weight_decay),
            bool(policy.cautious_weight_decay),
        )
        group = grouped.get(group_key)
        if group is None:
            group = {
                "params": [],
                "optimizer_type": policy.optimizer_type,
                "lr": lr * policy.lr_scale,
                "lr_scale": policy.lr_scale,
                "weight_decay": float(base_weight_decay),
                "base_weight_decay": float(base_weight_decay),
                "cautious_weight_decay": policy.cautious_weight_decay and base_weight_decay > 0.0,
                "parameter_names": [],
                "parameter_labels": [],
            }
            grouped[group_key] = group
        group["params"].append(param)
        group["parameter_names"].append(name)
        group["parameter_labels"].append(policy.label)
    return list(grouped.values())


def _is_embedding_param(name: str) -> bool:
    return name == "embedding.W" or name.startswith("embedding.") or ".embedding." in name


def _is_output_head_param(name: str) -> bool:
    return name == "output.1.W" or name.startswith("output.1.")


def _is_tied_output_head_param(
    module: torch.nn.Module,
    name: str,
    param: torch.nn.Parameter,
) -> bool:
    if not _is_output_head_param(name):
        return False
    embedding = getattr(module, "embedding", None)
    if embedding is None or not hasattr(embedding, "W"):
        return False
    return param is embedding.W


def _should_use_muon(name: str, param: torch.nn.Parameter) -> bool:
    if param.ndim != 2:
        return False
    if _is_embedding_param(name) or _is_output_head_param(name):
        return False
    return True


def _build_parameter_policy(
    module: torch.nn.Module,
    name: str,
    param: torch.nn.Parameter,
    *,
    optimizer_name: str,
    cautious_weight_decay: bool,
) -> ParameterPolicy:
    is_embedding_param = _is_embedding_param(name)
    is_tied_output_head_param = _is_tied_output_head_param(module, name, param)
    is_output_head_param = _is_output_head_param(name)

    if is_embedding_param or is_tied_output_head_param:
        return ParameterPolicy(
            name=name,
            label="embedding_like",
            optimizer_type="adamw",
            use_weight_decay=False,
        )
    if optimizer_name == "muon" and _should_use_muon(name, param):
        return ParameterPolicy(
            name=name,
            label="hidden_matrix",
            optimizer_type="muon",
            cautious_weight_decay=cautious_weight_decay,
        )
    if param.ndim >= 2:
        return ParameterPolicy(
            name=name,
            label="output_head" if is_output_head_param else "matrix",
            optimizer_type="adamw",
            cautious_weight_decay=cautious_weight_decay,
        )
    return ParameterPolicy(
        name=name,
        label="no_decay",
        optimizer_type="adamw",
        use_weight_decay=False,
    )


def _orthogonalize_update(update: torch.Tensor, *, ns_steps: int, eps: float) -> torch.Tensor:
    update_float = update.to(torch.float32)
    transposed = False
    if update_float.size(0) > update_float.size(1):
        update_float = update_float.transpose(0, 1)
        transposed = True

    update_float = update_float / (update_float.norm() + eps)
    for _ in range(ns_steps):
        gram = update_float @ update_float.transpose(0, 1)
        update_float = 1.5 * update_float - 0.5 * (gram @ update_float)

    if transposed:
        update_float = update_float.transpose(0, 1)
    return update_float
