import os

from setuptools import find_packages, setup

package_name = 'bloom_env'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            [os.path.join('share', 'ament_index', 'resource_index', 'packages', package_name)]),
        (os.path.join('share', package_name), ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='usv',
    maintainer_email='dev@example.com',
    description='Gym-style adapter for bloom-front tracking on the madine world',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'random_demo = bloom_env.random_demo:main',
            'collect_dataset = bloom_env.collect_dataset:main',
        ],
    },
)
