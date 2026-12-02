"""Frozen EquiFlex chemistry-single extraction and an aligned, resumable cache.

Only reference/template coordinates enter chemistry. Native coordinates are used
separately for MDN distance labels, never passed to the frozen backbone here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

DEFAULT_EQUIFLEX_CHECKPOINT = Path(__file__).resolve().parents[3] / 'weights' / 'weights.ckpt'

CHEMISTRY_KEYS = (
    'rec_atom_feats', 'rec_atom_ref_coords', 'rec_constraint_matrix', 'rec_bond_feats',
    'rec_uid_vec', 'esm_embeddings', 'lig_atom_feats', 'lig_atom_ref_coords',
    'lig_constraint_matrix', 'lig_bond_feats', 'lig_uid_vec', 'unimol_embeddings',
)


# Released slim weights (weights/weights.ckpt) and the full training checkpoint
# (step41000.ckpt) carry bit-identical EMA model parameters.
EQUIVALENT_BACKBONE_SHA256S = frozenset({
    '74290b6a0511d5f33a16aa41241fc2e02a976fc85f947b06d1f6baed95f10a42',
    '1618beb485e2ae3b5105c1279e02bdc290ce5e908e666e65713b09ac9cbf21e7',
})


def are_backbone_shas_equivalent(sha_a: str | None, sha_b: str | None) -> bool:
    if not sha_a or not sha_b:
        return False
    if sha_a == sha_b:
        return True
    return sha_a in EQUIVALENT_BACKBONE_SHA256S and sha_b in EQUIVALENT_BACKBONE_SHA256S


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def chemistry_inputs(pocket, ligand, esm, unimol, device='cpu'):
    """Build the exact unpadded chemistry inputs; no native coordinates/time."""
    result = {}
    for prefix, features in [('rec', pocket), ('lig', ligand)]:
        result[f'{prefix}_atom_feats'] = torch.as_tensor(features['atom_features']).float()[None]
        result[f'{prefix}_atom_ref_coords'] = torch.as_tensor(features['ref_coords']).float()[None]
        result[f'{prefix}_bond_feats'] = torch.as_tensor(features['bond_features']).float()[None]
        uid_key = 'residue_uid_vec' if prefix == 'rec' else 'ligand_uid_vec'
        result[f'{prefix}_uid_vec'] = torch.as_tensor(features[uid_key]).long()[None]
        constraint = features.get('constraint_matrix')
        if constraint is None:
            raise KeyError(f'{prefix} constraint_matrix is required by EquiFlex chemistry')
        constraint = torch.as_tensor(constraint).float()
        if constraint.ndim == 2:
            constraint = constraint[...,None]
        result[f'{prefix}_constraint_matrix'] = constraint[None]
    result['esm_embeddings'] = torch.as_tensor(esm).float()[None]
    result['unimol_embeddings'] = torch.as_tensor(unimol).float()[None]
    return {k: v.to(device) for k,v in result.items()}


class FrozenSingleExtractor:
    """Frozen EquiFlex EMA chemistry backbone in eval mode."""

    def __init__(self, checkpoint, device='cuda', expected_sha256=None):
        from equiflex.model.models import FlexModel
        self.checkpoint = Path(checkpoint).resolve()
        self.checkpoint_sha256 = sha256(self.checkpoint)
        if expected_sha256 and not are_backbone_shas_equivalent(self.checkpoint_sha256, expected_sha256):
            raise ValueError('EquiFlex checkpoint does not match the MDN/cache provenance')
        ckpt = torch.load(self.checkpoint, map_location='cpu', weights_only=False, mmap=True)
        config = ckpt['hyper_parameters']['config']
        model_config = config['model'] if isinstance(config, dict) else config.model
        if isinstance(model_config, dict):
            from equiflex.model.models import FlexConfig
            model_config = FlexConfig(**model_config)
        model = FlexModel(model_config)
        state = {}
        for key, value in ckpt['state_dict'].items():
            if key.startswith('model.'):
                state[key.removeprefix('model.').removeprefix('_orig_mod.')] = value
        model.load_state_dict(state, strict=True)
        ema = ckpt.get('ema_state_dict')
        if ema is not None:
            shadow = {k.removeprefix('_orig_mod.'): v for k, v in ema['shadow'].items()}
            missing = set(dict(model.named_parameters())) - set(shadow)
            if missing:
                raise ValueError(f'Incomplete EMA weights: {sorted(missing)[:5]}')
            with torch.no_grad():
                for name, param in model.named_parameters():
                    param.copy_(shadow[name])
            self.ema_decay = ema['decay']
        else:
            # Slim released weights (weights/weights.ckpt) already store EMA weights in state_dict.
            self.ema_decay = getattr(getattr(config, 'ema', None), 'decay', 0.9999)
        self.model = model.to(device).eval().requires_grad_(False)
        self.device = device
        self.single_dim = model.config.ns
        self.step = ckpt.get('global_step')

    @torch.inference_mode()
    def extract(self, pocket, ligand, esm, unimol):
        kwargs = chemistry_inputs(pocket, ligand, esm, unimol, self.device)
        q, pair = self.model.forward_chemistry(**kwargs)
        del pair
        q = q[0].float()
        if not torch.isfinite(q).all():
            raise ValueError('Nonfinite EquiFlex single representation')
        n_rec = len(pocket['atom_features'])
        return q[:n_rec].detach(), q[n_rec:].detach()

    def provenance(self):
        # Include chemistry implementation identity as well as checkpoint identity.
        root = Path(__file__).resolve().parents[1]
        return {'checkpoint':str(self.checkpoint), 'checkpoint_sha256':self.checkpoint_sha256,
                'checkpoint_step':self.step, 'ema_decay':self.ema_decay,
                'representation':'q_chem', 'single_dim':self.single_dim,
                'source_hashes':{name:sha256(root/name) for name in
                                 ('model/models.py','model/layers.py','scoring/single_features.py')}}


class SingleFeatureCache:
    """Features have the exact raw receptor/ligand atom ordering of ScorerCache."""

    def __init__(self, path, scorer_cache, allow_incomplete=False):
        self.path = Path(path)
        self.meta = json.loads((self.path/'meta.json').read_text())
        expected = sha256(scorer_cache.cache_dir/'index.npz')
        if self.meta['scorer_index_sha256'] != expected:
            raise ValueError('Single cache and distance cache have different system/atom indexing')
        self.complete = np.load(self.path/'complete.npy',mmap_mode='r')
        if self.meta['n_systems'] != len(scorer_cache) or self.complete.shape != (len(scorer_cache),):
            raise ValueError('Single cache system count does not match scorer cache')
        if not allow_incomplete and not self.complete.all():
            raise ValueError(f'Single cache incomplete: {int(self.complete.sum())}/{len(self.complete)} systems')
        self.arrays = {key:np.load(self.path/f'{key}_single.npy',mmap_mode='r') for key in ('rec','lig')}
        for key,count in [('rec','np'),('lig','nl')]:
            if self.arrays[key].shape != (int(scorer_cache.counts[count].sum()),self.meta['extractor']['single_dim']):
                raise ValueError(f'Invalid {key} single-feature array shape')
        self.offsets = scorer_cache.offsets
        self.counts = scorer_cache.counts

    def get(self, i, key):
        if not self.complete[i]:
            raise ValueError(f'Single representation missing for system index {i}')
        count = 'np' if key == 'rec' else 'nl'
        start,n = int(self.offsets[count][i]),int(self.counts[count][i])
        return self.arrays[key][start:start+n]


def extract_cache(extractor, data_root, cache_dir, out_dir, limit=None):
    """Append/resume feature extraction in existing scorer-cache order."""
    import time
    from equiflex.scoring.cache import ScorerCache
    cache = ScorerCache(cache_dir)
    out = Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    meta = {'version':1,'extractor':extractor.provenance(),
            'scorer_index_sha256':sha256(Path(cache_dir)/'index.npz'), 'n_systems':len(cache)}
    if (out/'meta.json').exists():
        if json.loads((out/'meta.json').read_text()) != meta:
            raise ValueError('Existing single-feature cache belongs to different weights/code/data')
    else:
        for key,count in [('rec','np'),('lig','nl')]:
            arr = np.lib.format.open_memmap(out/f'{key}_single.npy',mode='w+',dtype=np.float16,
                                            shape=(int(cache.counts[count].sum()),extractor.single_dim))
            del arr
        done = np.lib.format.open_memmap(out/'complete.npy',mode='w+',dtype=np.bool_,shape=(len(cache),))
        done[:] = False;done.flush();del done
        (out/'meta.json').write_text(json.dumps(meta,indent=2))
    done = np.load(out/'complete.npy',mmap_mode='r+')
    arrays = {key:np.load(out/f'{key}_single.npy',mmap_mode='r+') for key in ('rec','lig')}
    start = time.perf_counter();processed=0
    for i,sid in enumerate(cache.system_id):
        if done[i]:
            continue
        if limit is not None and processed >= limit:
            break
        folder = Path(data_root)/sid
        pocket = torch.load(folder/'pocket_features.pt',map_location='cpu',mmap=True,weights_only=False)
        ligand = torch.load(folder/'ligand_features.pt',map_location='cpu',mmap=True,weights_only=False)
        esm = torch.load(folder/'esm3_embeddings.pt',map_location='cpu',mmap=True,weights_only=False)
        unimol = torch.load(folder/'unimol_embeddings.pt',map_location='cpu',mmap=True,weights_only=False)
        from equiflex.prep.validation import validate_cached_unimol
        validate_cached_unimol(folder,ligand,unimol)
        for key, features in [('rec',pocket),('lig',ligand)]:
            # Check order against the exact arrays used to build MDN targets.
            if not np.array_equal(features['coords'].numpy(), cache.get(i,f'{key}_coords')):
                raise ValueError(f'Native coordinate/order mismatch: {sid}/{key}')
            if not np.array_equal(features['atom_features'].numpy().astype(np.float16),
                                  cache.get(i,f'{key}_atom_feats')):
                raise ValueError(f'Atom feature/order mismatch: {sid}/{key}')
        rec,lig = extractor.extract(pocket,ligand,esm,unimol)
        for key,value,count in [('rec',rec,'np'),('lig',lig,'nl')]:
            value = value.cpu().numpy().astype(np.float16)
            if not np.isfinite(value).all():
                raise ValueError(f'FP16 overflow in features: {sid}/{key}')
            offset,n = int(cache.offsets[count][i]),int(cache.counts[count][i])
            if value.shape != (n,extractor.single_dim):
                raise ValueError(f'Single-feature shape mismatch: {sid}/{key}')
            arrays[key][offset:offset+n] = value
            arrays[key].flush()
        done[i] = True;done.flush()  # Publish only after both arrays are durable.
        processed += 1
        if processed % 100 == 0 or processed <= 3:
            elapsed = time.perf_counter()-start
            print(f'{Path(cache_dir).name}: {int(done.sum())}/{len(cache)} complete; '
                  f'{elapsed/processed:.3f} s/system',flush=True)
    result = {'processed':processed,'complete':int(done.sum()),'total':len(cache),
              'elapsed_seconds':time.perf_counter()-start}
    print(json.dumps(result),flush=True)
    return result
