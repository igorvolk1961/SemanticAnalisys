from huggingface_hub import snapshot_download

model_name = "Qwen/Qwen3-32B-AWQ"
snapshot_download(repo_id= model_name )