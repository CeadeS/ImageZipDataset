from setuptools import setup, find_packages

setup(
    name='imagezipdataset',
    version='0.1.0',
    py_modules=['zipdataset'],
    url='https://github.com/CeadeS/ImageZipDataset',
    license='ISC License',
    author='Martin Hofmann',
    author_email='Martin.Hofmann@tu-ilmenau.de',
    description='Loading Images from Zipfiles Directly.',
    install_requires=[
       'numpy',
       'torch',
       'pandas',
       'Pillow'
       ],
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Education',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: ISC License (ISCL)',
        'Operating System :: POSIX :: Linux',
        'Operating System :: Microsoft :: Windows :: Windows 10',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],
)
