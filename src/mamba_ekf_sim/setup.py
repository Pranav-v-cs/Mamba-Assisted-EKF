from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'mamba_ekf_sim'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'models', 'diff_bot'), glob('models/diff_bot/*')),
        (os.path.join('share', package_name, 'models', 'rosario_bot'), glob('models/rosario_bot/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Team 5',
    maintainer_email='pranav.vijayakumar216@gmail.com',
    description='Procedurally generated Gazebo worlds and robot for the Mamba-assisted ESEKF project.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'generate_world = mamba_ekf_sim.terrain.generate_world:main',
            'ground_truth = mamba_ekf_sim.ground_truth:main',
            'base_driver = mamba_ekf_sim.base_driver:main',
            'rosario_driver = mamba_ekf_sim.rosario_driver:main',
            'terrain_lidar = mamba_ekf_sim.terrain_lidar:main',
        ],
    },
)
