"""Write rice_notsure_colab.ipynb with rice_notsure.py embedded."""
import json

src = open("/home/claude/rice_study/rice_notsure.py").read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


cells = [
    md("""# Does a rice disease model know when it is wrong on a new dataset?

Run the cells from top to bottom: **Runtime → Run all**. A GPU helps (Runtime → Change runtime type → T4 GPU), but it's not required.

**Before you start:** put the dataset zip files in your Google Drive, in a folder called `rice_data`:
- `RiceLeafSamples.zip`: *Rice Leaf Disease Image Samples* (Sethy, 5,932 images): https://data.mendeley.com/datasets/fwcj7stb8r/2
- `DhanShomadhan.zip`: *Dhan-Shomadhan* (field + white background): https://data.mendeley.com/datasets/znsxdctwtt/1
- `RiceBacterialFungal.zip`: *Rice Leaf Bacterial and Fungal Disease* (Hasan, 1,701 originals): https://data.mendeley.com/datasets/hx6f852hw4/2
- `RiceLeafBD.zip`: *RiceLeafBD* real-field set: https://data.mendeley.com/datasets/kx9rx8p2mz/1

On each Mendeley page click **Download All**, then rename the zip as above. Paddy Doctor (India, 10,407 images) is downloaded automatically.

At the end a file called `results_all.zip` downloads. Send it back in the chat."""),
    code("!pip -q install timm datasets\nimport os, glob, zipfile, shutil, subprocess, json\nos.makedirs('/content/data', exist_ok=True)"),
    code("%%writefile /content/rice_notsure.py\n" + src),
    md("## 1. Paddy Doctor (Tamil Nadu, India), downloaded automatically"),
    code("""from datasets import load_dataset
pd_root = '/content/data/PaddyDoctor'
if not os.path.exists(pd_root):
    ds = load_dataset('PawanKapakayala/paddy-disease-classification', split='train')
    names = ds.features['label'].names if hasattr(ds.features['label'], 'names') else None
    for i, ex in enumerate(ds):
        lab = names[ex['label']] if names else str(ex['label'])
        d = f'{pd_root}/{lab}'; os.makedirs(d, exist_ok=True)
        ex['image'].convert('RGB').save(f'{d}/{i:05d}.jpg', quality=95)
print({d: len(os.listdir(f'{pd_root}/{d}')) for d in sorted(os.listdir(pd_root))})"""),
    md("## 2. Your Mendeley zips from Google Drive"),
    code("""from google.colab import drive
drive.mount('/content/drive')
for z in sorted(glob.glob('/content/drive/MyDrive/rice_data/*.zip')):
    name = os.path.splitext(os.path.basename(z))[0]
    out = f'/content/data/{name}'
    if os.path.exists(out):
        continue
    with zipfile.ZipFile(z) as f:
        f.extractall(out)
    # Mendeley zips often contain more zips inside
    for inner in glob.glob(f'{out}/**/*.zip', recursive=True):
        with zipfile.ZipFile(inner) as f:
            f.extractall(os.path.splitext(inner)[0])
        os.remove(inner)
    print('unzipped', name)"""),
    code("""# Show the folders so we can check the class names (2-4 levels deep)
for root, dirs, files in os.walk('/content/data'):
    depth = root[len('/content/data'):].count(os.sep)
    imgs = [f for f in files if f.lower().endswith(('.jpg','.jpeg','.png'))]
    if depth <= 4 and (imgs or depth <= 2):
        print('  ' * depth + os.path.basename(root) + (f'  [{len(imgs)} images]' if imgs else ''))"""),
    md("## 3. Build the list of images (one label set for all datasets)"),
    code("""args = []
for name in sorted(os.listdir('/content/data')):
    root = f'/content/data/{name}'
    # Dhan-Shomadhan: keep field and white backgrounds as two separate datasets
    field = glob.glob(f'{root}/**/Field*Background*', recursive=True)
    white = glob.glob(f'{root}/**/White*Background*', recursive=True)
    if field and white:
        args += [f'DS_field={field[0]}', f'DS_white={white[0]}']
    else:
        args.append(f'{name}={root}')
print(args)
subprocess.run(['python', '/content/rice_notsure.py', 'manifest', '--data', *args,
                '--exclude', 'augment|rotat|flip', '--out', '/content/manifest.csv'], check=True)"""),
    md("## 4. Image features (two different ImageNet models)"),
    code("""for bb in ['efficientnet_b0', 'resnet50']:
    out = f'/content/feats_{bb}.npz'
    if not os.path.exists(out):
        subprocess.run(['python', '/content/rice_notsure.py', 'features', '--manifest', '/content/manifest.csv',
                        '--backbone', bb, '--out', out, '--batch', '64'], check=True)"""),
    md("## 5. Experiments (about 30-90 minutes)"),
    code("""for bb in ['efficientnet_b0', 'resnet50']:
    out = f'/content/results_{bb}'
    os.makedirs(out, exist_ok=True)
    if bb == 'resnet50' and os.path.exists('/content/results_efficientnet_b0/groups.npy'):
        shutil.copy('/content/results_efficientnet_b0/groups.npy', out)   # reuse duplicate groups
    subprocess.run(['python', '/content/rice_notsure.py', 'run', '--manifest', '/content/manifest.csv',
                    '--features', f'/content/feats_{bb}.npz', '--out', out,
                    '--reps', '5', '--ks', '1,5,10,20', '--kreps', '3'], check=True)"""),
    code("""with zipfile.ZipFile('/content/results_all.zip', 'w') as z:
    z.write('/content/manifest.csv', 'manifest.csv')
    for f in glob.glob('/content/results_*/results.json'):
        z.write(f, f.replace('/content/', ''))
from google.colab import files
files.download('/content/results_all.zip')"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("/home/claude/rice_study/rice_notsure_colab.ipynb", "w"), indent=1)
print("ok", len(cells), "cells")
