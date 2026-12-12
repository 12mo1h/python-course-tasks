#qrcode generator

import qrcode  
img=qrcode.make('https://github.com/12mo1h')
img.save('qrcode.png')
print('Saved qrcode.png')
