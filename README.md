# Traditional Control Algorithm

This folder contains classic control examples for the cart-pole system.

## Included scripts

- PID_Cart_Pole_System.py
- LQR_Cart_Pole_System.py
- MPC_Cart_Pole_System.py

## Requirements

Python 3.9+ is recommended.

Main dependencies:
- numpy
- matplotlib
- scipy

Install dependencies:

```powershell
pip install numpy matplotlib scipy
```

## Run examples

```powershell
python PID_Cart_Pole_System.py
python LQR_Cart_Pole_System.py
python MPC_Cart_Pole_System.py
```

## Upload to GitHub via SSH

1. Generate SSH key (if you do not have one yet):

```powershell
ssh-keygen -t ed25519 -C "your_email@example.com"
```

2. Start ssh-agent and add key:

```powershell
Get-Service ssh-agent | Set-Service -StartupType Automatic
Start-Service ssh-agent
ssh-add $env:USERPROFILE\.ssh\id_ed25519
```

3. Copy public key and add it in GitHub:

```powershell
Get-Content $env:USERPROFILE\.ssh\id_ed25519.pub
```

Then open GitHub: Settings -> SSH and GPG keys -> New SSH key.

4. Test SSH connection:

```powershell
ssh -T git@github.com
```

5. Initialize and push this folder as a repo:

```powershell
cd E:/Project_Learning/Motion_Control_Learning/Motion_Control_Algorothm_Learning/Traditional_control_Algorithm
git init
git add .
git commit -m "Initial commit: traditional control algorithms"
git branch -M main
git remote add origin git@github.com:YOUR_GITHUB_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

## Notes

- This folder can be managed as an independent repository.
- If you later initialize a Git repository at Project_Learning root, keep in mind this folder would become a nested repository.