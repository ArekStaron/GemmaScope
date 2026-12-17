import torch
from transformers import AutoModelForCausalLM , AutoTokenizer
from datasets import load_dataset
from model import JumpRELUSAE , mse_loss 
import time
import os
import math

os.makedirs("loss" , exist_ok=True)
os.makedirs("checkpoints" , exist_ok=True)

with open("loss/loss.csv" , "w") as file:
    file.write("step,loss,mse,fvu,l0\n")

device = "cuda"

data = load_dataset("HuggingFaceFW/fineweb-edu" ,streaming=True , split="train")


gemma = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2-2b",
    dtype=torch.float16,
    device_map=device
)

tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")


SAE_model = JumpRELUSAE().to(device)

class StopForwad(Exception): pass

acts = {}
def hook(module , inp , out):
    acts["vector"] = out[0]
    raise StopForwad



lr = 7e-5
start_lr = 0.1 * lr
WARM_UP = 1000

def get_lr(step):
    if step >= WARM_UP:
        return lr
    progres = step/WARM_UP
    factor = 0.5 * (1-math.cos(math.pi * progres))
    
    return start_lr + (lr-start_lr) * factor
    
lam = 0.01
LAM_WARM_UP = 10_000

def get_lam(step):
    return lam * min(1.0 ,step/LAM_WARM_UP)

def shuffle(t):
    return t[torch.randperm(t.size(0) , device = t.device)]


h = gemma.model.layers[13].register_forward_hook(hook)


optimizer = torch.optim.Adam(SAE_model.parameters(), betas= (0.0,0.999))


token_count = 0
total_tokens = 400_000_000
step = 0

gemma_emb = 2304
BATCH_SIZE = 4096


token_pool = torch.empty(0,gemma_emb , device=device)
TOKEN_POOL_SIZE = 100_000

PRINT_EVERY = 10
SAVE_EVERY = 10_000
t_start = time.time()


def get_activations(text):
    token = tokenizer(text , return_tensors = "pt")
    token_ids = token.input_ids.to(device)

    with torch.no_grad():
        try:
            gemma(token_ids)
        except StopForwad:
            pass

    v = acts["vector"].float()
    assert torch.isfinite(v).all()

    # skip the BOS token, its norm is much bigger than the others
    v = v[1:]
    scale_v = math.sqrt(gemma_emb)
    v = v/scale_v

    return v , token_ids.shape[-1]


def log_step(step , x , x_hat , loss , l0):
    mse = mse_loss(x , x_hat)
    l0_penalty = get_lam(step) * l0
    variance = ((x - x.mean(dim=0))**2).sum(-1).mean()
    
    # fvu: 0 = perfect reconstruction , 1 = as bad as always predicting the mean
    fvu = mse / variance
    thr = SAE_model.threshold

    print(f"step:{step}| loss:{loss.item():.4f}| mse:{mse.item():.4f}| l0_penalty:{l0_penalty.item():.4f}| fvu:{fvu.item():.4f}| l0:{l0.item():.1f}| thr min/mean/max:{thr.min().item():.5f}/{thr.mean().item():.5f}/{thr.max().item():.5f}| lr:{get_lr(step):.2e}| lam:{get_lam(step):.2e}")

    with open("loss/loss.csv" , "a") as file:
        file.write(f"{step},{loss.item()},{mse.item()},{fvu.item()},{l0.item()}\n")


def save_checkpoint(step , token_count , loss , l0):
    checkpoint = {
        "model" : SAE_model.state_dict(),
        "optimizer" : optimizer.state_dict(),
        "data" : data.state_dict(),
        "step" : step,
        "token_count" : token_count,
        "loss" : loss.item(),
        "l0" : l0.item(),
        "config" : {
            "d_model" : gemma_emb,
            "d_sea" : SAE_model.W_dec.shape[0],
            "lr" : lr,
            "lam" : lam,
            "batch_size" : BATCH_SIZE
        }
    }
    torch.save(checkpoint , f"checkpoints/sae_{step}.pt")
    print(f"--- SAVED checkpoints/sae_{step}.pt| tokens:{token_count}| loss:{loss.item():.4f}| l0:{l0.item():.1f}")


def log_pool(n_tokens , token_count , fired , t_0):
    t_1 = time.time()
    tok_per_sec = n_tokens/(t_1-t_0)

    total_speed = token_count/(t_1-t_start)
    hours_left = (total_tokens-token_count)/total_speed/3600

    silent = (~fired).sum().item()
    silent_percent = 100 * silent/fired.shape[0]

    print(f"--- POOL END| tokens:{token_count}/{total_tokens}| silent features:{silent} ({silent_percent:.1f}%)")
    print(f"--- SAE time:{t_1-t_0:.1f}s| SAE tok/s:{tok_per_sec:.0f}| total tok/s:{total_speed:.0f}| hours left:{hours_left:.1f}| max_memory:{torch.cuda.max_memory_allocated()/1e9:.2f}GB")


for text in data:
    v , n_new = get_activations(text["text"])
    token_count += n_new
    token_pool = torch.cat([token_pool,v])

    if token_pool.size(0) >= TOKEN_POOL_SIZE:
        t_0 = time.time()

        n_tokens = token_pool.size(0)
        print(f"tokens in pool size: {n_tokens}")
        token_pool = shuffle(token_pool)

        # which features were active at least once in this pool (the rest may be dead)
        fired = torch.zeros(SAE_model.threshold.shape[0] , dtype=torch.bool , device=device)

        while token_pool.size(0) >= BATCH_SIZE:
            step +=1

            x = token_pool[:BATCH_SIZE]
            token_pool = token_pool[BATCH_SIZE:]

            f ,x_hat , active =  SAE_model(x)
            l0 = active.sum(-1).mean()
            loss = mse_loss(x , x_hat) + get_lam(step) * l0

            for p in optimizer.param_groups:
                p["lr"] = get_lr(step)

            loss.backward()
            optimizer.step()

            # keep every feature direction at length 1, so f alone says how strong a feature is
            with torch.no_grad():
                SAE_model.W_dec /= SAE_model.W_dec.norm(dim=-1 , keepdim=True)

            optimizer.zero_grad()       

            fired = fired | (active > 0).any(dim=0)

            if step % PRINT_EVERY == 0:
                log_step(step , x , x_hat , loss , l0)

            if step % SAVE_EVERY == 0:
                save_checkpoint(step , token_count , loss , l0)

        log_pool(n_tokens , token_count , fired , t_0)

    if token_count >= total_tokens:
        break

torch.save(SAE_model.state_dict() , "sae.pt")
print(f"training finished| steps:{step}| tokens:{token_count}| saved: sae.pt")
