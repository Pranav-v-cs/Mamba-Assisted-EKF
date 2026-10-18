from glob import glob

from setuptools import find_packages, setup

package_name = 'mamba_ekf'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Sandeep Suresh',
    maintainer_email='sandeepsuresh00800@gmail.com',
    description='Mamba-assisted adaptive error-state EKF localization.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'esekf_node = mamba_ekf.nodes.esekf_node:main',
            'mamba_node = mamba_ekf.nodes.mamba_node:main',
            'bag_to_npz = mamba_ekf.training.bag_to_npz:main',
            'train_dynamics = mamba_ekf.training.train:main',
        ],
    },
)
