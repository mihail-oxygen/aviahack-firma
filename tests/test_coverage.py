import tempfile,unittest,json,gzip
from pathlib import Path
from coverage.manage import import_csv,FIELDS
class ImportTests(unittest.TestCase):
 def test_filter_and_preserve_on_error(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); f=p/'in.csv'; out=p/'out'
   row='LTE,250,1,1,2,0,129.7,62.0,1000,3,1,1,2,0'
   f.write_text(','.join(FIELDS)+'\n'+row+'\nLTE,250,1,1,3,0,37.6,55.7,1000,3,1,1,2,0\n')
   m=import_csv(f,out,[105,55,163,77],{'snapshot':'test'})
   self.assertEqual(m['counts']['cells'],1)
   current=(out/'latest.json').read_bytes()
   g=json.loads((out/json.loads(current)['geojson']).read_text())
   self.assertEqual(g['features'][0]['properties']['coverage_status'],'unknown')
   f.write_text('broken')
   with self.assertRaises(ValueError): import_csv(f,out,[105,55,163,77],{})
   self.assertEqual((out/'latest.json').read_bytes(),current)
 def test_headerless_gzip_and_empty_region(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); f=p/'in.csv.gz'
   with gzip.open(f,'wt') as stream: stream.write('GSM,250,2,1,2,0,129,62,0,1,1,1,2,0\n')
   self.assertEqual(import_csv(f,p/'out',[105,55,163,77],{})['counts']['cells'],1)
   with self.assertRaises(ValueError): import_csv(f,p/'empty',[0,0,1,1],{})
if __name__=='__main__': unittest.main()
