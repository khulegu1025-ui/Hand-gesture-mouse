# Running in Visual Studio

Works in Visual Studio 2022 or later with the **Python development** workload
(Visual Studio Installer, *Modify*, tick **Python development**).

## 1. Open
**File, Open, Project/Solution** and choose `HandGestureMouse.sln` in this folder.

## 2. Pick the Python environment (once)
Solution Explorer, right-click **Python Environments**, **Add Environment**:

- **Easiest:** use the global *Python 3.13* if it already has the packages (this project was checked there).
- **Or** create a virtual environment named `.venv` and tick **Install packages from requirements.txt**.
  (Or double-click `setup.bat` first; Visual Studio then finds `.venv`.)

Then run `python download_model.py` once (or `setup.bat`) to fetch the hand model.

## 3. Run
The start-up file is `run_controller.py` with the argument `--dry-run` (safe: the mouse does not move).

- **Debug, Start Without Debugging (Ctrl+F5)** starts it. Press **Q** in the camera window to quit.
- To go live: right-click the project, **Properties, Debug**, clear **Script Arguments**.
- To run something else: right-click a file such as `collect_data.py` or `train_model.py`, **Set as Startup File**,
  then Ctrl+F5.
- The Streamlit control center: **View, Terminal**, then
  `python -m streamlit run app.py`
- Tests: **Test, Test Explorer** (pytest), or `python -m pytest` in the terminal.

The full recording and training instructions are in [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md).
