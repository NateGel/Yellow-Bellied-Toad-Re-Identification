import os
import traceback

# Important env vars for macOS + faiss/OpenMP
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Prefer spawn for multiprocessing on macOS
try:
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
except Exception:
    pass

print('Starting debug script')

try:
    # Delay imports that may load native libs until after env vars are set
    from Data.splits import get_loader

    dl = get_loader('train', num_workers=0, batch_size=1)
    print('Created loader; dataset length=', len(dl.dataset))

    # Access first item
    sample = dl.dataset[0]
    print('Sample loaded successfully')
    print('Types:', [type(x) for x in sample])
    try:
        img, label, individual_id, element_id = sample
        print('Label types:', type(label), type(individual_id), type(element_id))
        # If img is a tensor, print shape; if PIL image, print size
        try:
            import torch
            if hasattr(img, 'shape'):
                print('Image tensor shape:', tuple(img.shape))
        except Exception:
            try:
                print('PIL image size:', img.size)
            except Exception:
                pass
    except Exception as e:
        print('Unexpected sample structure:', e)

except Exception as e:
    print('Exception during debug:')
    traceback.print_exc()
