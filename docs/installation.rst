.. _installation:

Installation
~~~~~~~~~~~~~~

.. note::
    The software has been tested on Python 3.12 and 3.13.

The software is installed with pip from
`PyPI <https://pypi.org/project/musealign/>`_ and run with commands in a terminal.
The installation process consists of the following steps:

1. :ref:`Create a clean Python environment <venv>` (**optional - but strongly
   recommended**).
2. :ref:`Install the software <install_package>`.
3. :ref:`Get the repository <get_code>` (**optional**: needed for the
   :ref:`worked example <worked_example>` data and the helper scripts in ``dev/``,
   such as the :ref:`configuration file sorter <sorter>`).

We provide both a quick guide for experienced Python users and a more detailed
guide for users who are new to Python environments.

Quick guide for experienced Python users
-----------------------------------------

1. Create and activate a new Python 3.12 environment.
2. Install the software:

.. code-block:: bash

    pip install musealign

3. Optionally, clone the repository for the worked example data and the helper
   scripts in ``dev/``:

.. code-block:: bash

    git clone https://github.com/KostasValeckas/musealign.git


Detailed guide for users new to Python environments
----------------------------------------------------

.. _venv:

1. Create a clean Python environment
====================================

To ensure the best possible stability of the software and to avoid version
conflicts with other Python packages on your system, it is **strongly
recommended** to create a clean Python environment for running the software.
You can skip directly to
:ref:`getting the code <get_code>` if you prefer not to use a clean environment -
in that case you might experience software bugs due to version conflicts that are
not accounted for in this documentation.

**Using Anaconda (conda) (recommended):**

To create a new virtual environment using Anaconda, run the following command in
your terminal (if you are using Windows, do this and all following commands from
the Anaconda Prompt):

.. code-block:: bash

    conda create --name muse_registration python=3.12

You can replace ``muse_registration`` with any name you like. This will create a
new environment with Python 3.12 installed.

To activate the environment, run:

.. code-block:: bash

    conda activate muse_registration

**Using venv (standard Python):**

To create a new virtual environment using venv (standard Python), make sure you
have Python 3.12 installed, then run the following command in your terminal:

.. code-block:: bash

    python3.12 -m venv muse_registration

You can replace ``muse_registration`` with any name you like. This will create a
new environment with Python 3.12 installed.

.. note::

    If you are using Windows, you might need to run the following command instead:

    .. code-block:: powershell

        python -m venv muse_registration

    This is because the Python executable might not be named ``python3.12`` on
    Windows. In that case, you can check which version of Python is used by
    running:

    .. code-block:: powershell

        python --version

    If the Python version printed is not 3.12, you have several options:

    1. If your version is close to 3.12, you will most likely be fine. Otherwise,
       try one of the following steps.
    2. Install Anaconda and create the environment using the conda command as
       described above.
    3. Set the Python version used by the terminal by adding the Python
       installation directory to the PATH environment variable. See
       `How to add Python to PATH <https://realpython.com/add-python-to-path/>`_
       for more information.

To activate the environment, run:

For Linux/MacOS:

.. code-block:: bash

    source muse_registration/bin/activate

where ``muse_registration/bin/activate`` is the path to the activate script in the
environment.

For Windows:

.. code-block:: powershell

    # In PowerShell
    .\muse_registration\Scripts\Activate.ps1

    # In cmd.exe
    .\muse_registration\Scripts\activate.bat

where ``muse_registration\Scripts`` is the path to the activate scripts in the
environment.

.. _install_package:

2. Install the software
=======================

With your environment activated, install the software with pip:

.. code-block:: bash

    pip install musealign

This installs the package ``musealign`` with its dependencies,
and the commands:

* ``musealign-hybrid`` - :ref:`hybrid run <hybrid>`,
* ``musealign-single`` - :ref:`single method run <run>`,
* ``musealign-manual`` - manual alignment of one exposure.

After the installation is complete, you can check that everything is in place by
running:

.. code-block:: bash

    musealign-single --help

If the installation worked, this prints the usage of the
:ref:`single method run <run>`.

To update to the newest version later, run:

.. code-block:: bash

    pip install --upgrade musealign

.. _get_code:

3. Get the repository (optional)
================================

The pip package contains only the software. The data of the
:ref:`worked example <worked_example>` and the helper scripts in ``dev/`` (such as
the :ref:`configuration file sorter <sorter>`) are only in the
`repository <https://github.com/KostasValeckas/musealign>`_. To get them, clone it:

.. code-block:: bash

    git clone https://github.com/KostasValeckas/musealign.git

or download it as a ZIP file from the repository page (**Code** -> **Download
ZIP**). Continue with :ref:`getting started <getting_started>`.

Installing from the repository
==============================

To install the newest (unreleased) version, or to change the code, install the
software from the repository root (the directory with the file ``setup.cfg`` in
it) instead of from PyPI:

.. code-block:: bash

    cd musealign
    pip install -e .

The ``-e`` (editable) option makes changes to the code take effect without
installing again. See :ref:`development <developer>` for more.
