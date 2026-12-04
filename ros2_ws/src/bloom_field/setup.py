from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'bloom_field'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            [os.path.join('share', 'ament_index', 'resource_index', 'packages', package_name)]),
        (os.path.join('share', package_name), ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'data'),
            glob(os.path.join('bloom_field', 'data', '*'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='usv',
    maintainer_email='dev@example.com',
    description='Bloom concentration field (advection-diffusion) on real lake geometry',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'bloom_field_node = bloom_field.field_node:main',
            'fluorometer_sim = bloom_field.fluorometer:main',
        ],
    },
)
