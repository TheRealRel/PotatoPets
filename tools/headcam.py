# Close-up of a statue's head: perspective-free ortho crop of preview.py's view at high resolution.
import sys, subprocess
from PIL import Image
d, name, out = sys.argv[1:4]
subprocess.run([sys.executable, '-I', '/tmp/petsw/tools/preview.py', d, name, '/tmp/petsw/out/_hc.png', '0', '1600'], check=True)
a = Image.open('/tmp/petsw/out/_hc.png')
W = Image.new('RGB', (1000, 500))
W.paste(a.crop((150, 0, 650, 500)), (0, 0)); W.paste(a.crop((1600 + 450, 0, 1600 + 950, 500)), (500, 0))
W.save(out)
