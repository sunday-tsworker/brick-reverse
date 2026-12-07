import sys, json
sys.path.insert(0,'ai-pipeline'); sys.path.insert(0,'.')
import part_segmenter as ps
d='debug_runs/20261204_103115_aca07512/'
h=ps.detect_lego_semantic_regions([d+'01_input_01.png',d+'01_input_02.png',d+'01_input_03.png'],['right','front','back'])
json.dump(h,open('.agents/r4_work/hints_real.json','w'),indent=1,default=str)
print(len(h))
