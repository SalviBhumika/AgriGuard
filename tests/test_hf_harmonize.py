import numpy as np
import pandas as pd
from PIL import Image
from src.data.harmonize_hf_manifest import harmonize

def test_explicit_hf_label_mapping_preserves_original_splits(tmp_path):
    rows=[]
    for i,split in enumerate(['train']*4+['val']*2+['test']*2):
        image=tmp_path/f'image_{i}.png';mask=tmp_path/f'mask_{i}.png'
        Image.fromarray(np.zeros((4,5,3),dtype=np.uint8)).save(image)
        Image.fromarray(np.array([[0,1,2,0,1]]*4,dtype=np.uint8)).save(mask)
        rows.append({'image_path':str(image),'raw_mask_path':str(mask),'source_id':f'source_{i}','official_split':split})
    manifest=tmp_path/'raw.csv';pd.DataFrame(rows).to_csv(manifest,index=False)
    result=harmonize(manifest,tmp_path/'out',crop_ids=[1],weed_ids=[2],background_ids=[0])
    assert result.split.value_counts().to_dict()=={'train':4,'val':2,'test':2}
    mapped=np.asarray(Image.open(result.iloc[0].mask_path))
    assert set(np.unique(mapped).tolist())=={0,1,2}

def test_hf_mapping_rejects_unmapped_id(tmp_path):
    rows=[]
    image=tmp_path/'image.png';mask=tmp_path/'mask.png'
    Image.fromarray(np.zeros((4,5,3),dtype=np.uint8)).save(image)
    Image.fromarray(np.array([[0,1,7,0,1]]*4,dtype=np.uint8)).save(mask)
    rows.append({'image_path':str(image),'raw_mask_path':str(mask),'source_id':'src_1','official_split':'train'})
    manifest=tmp_path/'raw.csv';pd.DataFrame(rows).to_csv(manifest,index=False)
    try:
        harmonize(manifest,tmp_path/'out',crop_ids=[1],weed_ids=[2],background_ids=[0])
    except ValueError as e:
        assert 'Unmapped IDs' in str(e)
    else:
        raise AssertionError('Unmapped class IDs must be rejected')
