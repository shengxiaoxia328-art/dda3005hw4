# GitHub Upload Guide

This guide will help you upload this project to GitHub.

## Prerequisites

1. **Install Git** (if not already installed)
   - Download from: https://git-scm.com/downloads
   - Follow the installation wizard

2. **Create a GitHub Account** (if you don't have one)
   - Go to: https://github.com
   - Sign up for a free account

## Method 1: Using the Batch Scripts (Recommended)

### Step 1: Initialize Git Repository
1. Double-click `setup_git.bat`
2. This will:
   - Initialize a git repository
   - Add all files
   - Create an initial commit

### Step 2: Create GitHub Repository
1. Go to https://github.com
2. Click the "+" icon in the top right
3. Select "New repository"
4. Enter a repository name (e.g., `numerical-methods-eigenvalue`)
5. Choose Public or Private
6. **DO NOT** initialize with README, .gitignore, or license (we already have these)
7. Click "Create repository"

### Step 3: Upload to GitHub
1. Copy the repository URL from GitHub (e.g., `https://github.com/yourusername/repo-name.git`)
2. Double-click `upload_to_github.bat`
3. Paste the repository URL when prompted
4. Follow the authentication prompts if needed

## Method 2: Manual Steps

### Step 1: Initialize Git
```bash
cd "d:\desktop\新建文件夹"
git init
```

### Step 2: Configure Git (if first time)
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### Step 3: Add Files
```bash
git add .
```

### Step 4: Create Initial Commit
```bash
git commit -m "Initial commit: Numerical methods for eigenvalue problems and polynomial root finding"
```

### Step 5: Create GitHub Repository
1. Go to https://github.com
2. Click "+" → "New repository"
3. Name it (e.g., `numerical-methods-eigenvalue`)
4. **DO NOT** initialize with README, .gitignore, or license
5. Click "Create repository"

### Step 6: Connect and Push
```bash
git remote add origin https://github.com/yourusername/repo-name.git
git branch -M main
git push -u origin main
```

## Authentication

If you encounter authentication issues:

### Option 1: GitHub CLI (Recommended)
1. Install GitHub CLI: https://cli.github.com/
2. Run: `gh auth login`
3. Follow the prompts

### Option 2: Personal Access Token
1. Go to GitHub Settings → Developer settings → Personal access tokens → Tokens (classic)
2. Generate new token with `repo` scope
3. Use token as password when pushing

### Option 3: SSH (Advanced)
1. Generate SSH key: `ssh-keygen -t ed25519 -C "your_email@example.com"`
2. Add to GitHub: Settings → SSH and GPG keys
3. Use SSH URL: `git@github.com:username/repo.git`

## Files Included

The repository includes:
- ✅ All Python implementation files
- ✅ README.md (project documentation)
- ✅ .gitignore (excludes unnecessary files)
- ✅ Original PDF exercise sheet
- ✅ Generated comparison image

## Troubleshooting

### "Git is not recognized"
- Install Git from https://git-scm.com/
- Restart your terminal/command prompt

### "Authentication failed"
- Use GitHub CLI: `gh auth login`
- Or use Personal Access Token
- Or switch to SSH authentication

### "Repository not found"
- Make sure the repository exists on GitHub
- Check the repository URL is correct
- Verify you have access to the repository

### "Nothing to commit"
- Files may already be committed
- Check with: `git status`
- If needed, add files: `git add .`

## Next Steps After Upload

1. **Add a description** to your GitHub repository
2. **Add topics/tags** (e.g., `numerical-methods`, `python`, `eigenvalue`, `qr-algorithm`)
3. **Create releases** for major versions
4. **Add collaborators** if working in a team

## Repository Structure

```
.
├── README.md                          # Project documentation
├── .gitignore                         # Git ignore rules
├── problem2a_power_method.py          # Power Method
├── problem2b_inverse_iteration.py    # Inverse Iteration
├── problem2c_rayleigh_quotient.py    # Rayleigh Quotient Iteration
├── problem3b_qr_algorithm.py          # QR Algorithm
├── problem3c_modified_polynomial.py   # Modified Polynomial Analysis
├── sheet_04_numm_25.pdf              # Original exercise sheet
├── polynomial_comparison.png         # Generated visualization
└── ... (other files)
```

## Support

If you encounter any issues:
1. Check Git is installed: `git --version`
2. Check GitHub connection: `gh auth status` (if using GitHub CLI)
3. Verify repository URL is correct
4. Check network connection

Good luck with your upload! 🚀

