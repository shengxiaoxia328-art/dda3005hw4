@echo off
chcp 65001 >nul
echo ========================================
echo Git Repository Setup
echo ========================================
echo.

REM Check if git is installed
git --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Git is not installed or not in PATH
    echo Please install Git from https://git-scm.com/
    pause
    exit /b 1
)

echo Step 1: Initializing Git repository...
git init
if errorlevel 1 (
    echo ERROR: Failed to initialize git repository
    pause
    exit /b 1
)
echo ✓ Git repository initialized
echo.

echo Step 2: Adding all files...
git add .
if errorlevel 1 (
    echo ERROR: Failed to add files
    pause
    exit /b 1
)
echo ✓ Files added to staging area
echo.

echo Step 3: Creating initial commit...
git commit -m "Initial commit: Numerical methods for eigenvalue problems and polynomial root finding"
if errorlevel 1 (
    echo ERROR: Failed to create commit
    echo Note: If this is your first time using git, you may need to configure:
    echo   git config --global user.name "Your Name"
    echo   git config --global user.email "your.email@example.com"
    pause
    exit /b 1
)
echo ✓ Initial commit created
echo.

echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo Next steps to upload to GitHub:
echo.
echo 1. Go to https://github.com and create a new repository
echo 2. Copy the repository URL (e.g., https://github.com/username/repo-name.git)
echo 3. Run the following commands:
echo.
echo    git remote add origin YOUR_REPOSITORY_URL
echo    git branch -M main
echo    git push -u origin main
echo.
echo Or use the upload_to_github.bat script after creating the repository.
echo.
pause

