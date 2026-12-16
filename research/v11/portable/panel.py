"""Generate an original benchmark panel. No user prompts or benchmark text embedded.

Run from the reproduction engine after preparing the models. The .hpp file
contains only generated token IDs and the digests of the exact shipped files.
"""
from pathlib import Path
from tokenizers import Tokenizer
import hashlib,json
here=Path(__file__).resolve().parent
root=here.parent
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
openers=[
   'We opened the small blue notebook at the back of the library.',
   'The first results from the instrument arrived just after sunset.',
   'By the time the boat was ready for its trial the fog was lifting.',
   'A railway engineer was asked to retime a service along the coast.',
   'Two students set out to measure the length of a winding road.',
   'A city garden now has a seed exchange and a shelf for spare pots.',
   'The earliest records of the town describe a bridge with six arches.',
   'A weather station in the hills records the wind twice an hour.',
   'Making sourdough at home is an experiment you can taste.',
   'Before every concert the stage manager checks the microphones.',
   'The best place to see the whole valley is the old observatory.',
   'To calculate the area of a field, begin by drawing its boundary.',
   'A small museum had room for only a few of the donated paintings.',
   'Which materials work well for a lightweight bicycle frame?',
   'I wanted to know how long a cup of tea stays warm outdoors.',
   'On Monday a school began using the new library checkout system.',
   'Balloon flights are a simple way to study the upper atmosphere.',
   'A new footpath makes it easier to reach the market from the river.',
   'The volunteer repair shop opens its doors every Saturday morning.',
   'There are two ways to compare these sets of measurements.',
   'The camera on the roof took a photograph every ten minutes.',
   'Some languages have more than one way to express the same idea.',
   'During the winter the island receives one mail delivery per week.',
   'Light scattered from the ocean can reveal tiny changes in color.',
   'My uncle left me a pocket watch with three letters on the dial.',
   'The two new timetables disagree on where the buses will stop.',
   'A good design starts with knowing exactly what will be measured.']
tails=[
  ' The plan for the day was written down in advance. One person checked every entry against the original notes while two others counted the items on the table. After a short break they met in the courtyard to compare what they had found. Everyone agreed that the most interesting result came at the very end of the morning.',
  ' Here is a question for the next meeting. How can we compare the two options and be sure that we have given each one a fair chance? Start by making a list of things that must remain fixed. Then repeat the observation several times with the order reversed and record the difference on each occasion.',
  ' Chapter one. At first there seemed to be very little to explain. The only clue was a pencil mark on the corner of a folded map. When the paper was held up to the light, a second line became visible. It led across the river and into the middle of the little town, just past the school.',
  ' The following notes describe what happened in the space of one afternoon. A short message reached the office before lunch. It gave the starting time, a list of the tools we would need, and the name of a person who could answer questions. We wrote back right away to confirm our plans for the rest of the week.']
def make():
    tok=Tokenizer.from_file('inputs/tokenizer.json')
    panel=[tok.encode(s+tails[i%4],add_special_tokens=False).ids[:64] for i,s in enumerate(openers)]
    assert len(set(map(tuple,panel)))==27 and all(len(x)==64 and max(x)<50257 for x in panel)
    read=lambda p:json.loads((root/p).read_text())
    keys={k:v['sha256']for r in ['calibrated/results','equaltotal/data','levels/data']for k,v in read(r+'/freeze.json')['arms'].items()}
    keys['signed']=read('secant/data/followup/freeze.json')['weights']['new']['sha256']
    keys['projected']=sha('runtime/models/projected.bin')
    lines=['#pragma once','static const int panel[27][64]={']
    lines+=['    {'+','.join(map(str,row))+'},'for row in panel]
    lines+=['};','static const std::map<std::string,std::string> hashes={']
    for name in ['projected','runtime_codes','stock','mixed','rows','matrix','signed']:
        lines.append('    {"'+name+'","'+keys[name]+'"},')
    lines+=['};']
    (here/'panel.hpp').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':make()
