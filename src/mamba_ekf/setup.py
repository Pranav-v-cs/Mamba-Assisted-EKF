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
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.rviz')),
        ('share/' + package_name + '/config/scenarios', glob('config/scenarios/*.yaml')),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    extras_require={'test': ['pytest']},
    zip_safe=True,
    maintainer='Sandeep Suresh',
    maintainer_email='sandeepsuresh00800@gmail.com',
    description='Mamba-assisted adaptive error-state EKF localization.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'esekf_node = mamba_ekf.nodes.esekf_node:main',
            'mamba_node = mamba_ekf.nodes.mamba_node:main',
            'disturbance_injector = mamba_ekf.nodes.disturbance_injector:main',
            'drive = mamba_ekf.nodes.drive:main',
            'demo_compare = mamba_ekf.nodes.compare:main',
            'bag_to_npz = mamba_ekf.training.bag_to_npz:main',
            'train_dynamics = mamba_ekf.training.train:main',
            'evaluate_localization = mamba_ekf.evaluation.evaluate:main',
            'benchmark_model = mamba_ekf.evaluation.benchmark:main',
            'run_experiment = mamba_ekf.experiments.runner:main',
            'analyze_experiment = mamba_ekf.experiments.analysis:main',
            'worked_example = mamba_ekf.experiments.worked_example:main',
            'pi_bundle = mamba_ekf.experiments.pi_bundle:main',
        ],
    },
)
