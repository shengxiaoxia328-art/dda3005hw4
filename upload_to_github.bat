@echo off
chcp 65001 >nul
echo ========================================
echo Upload to GitHub
echo ========================================
echo.

REM Check if git repository exists
if not exist .git (
    echo Git repository not found. Initializing...
    git init
    if errorlevel 1 (
        echo ERROR: Failed to initialize git repository
        echo Please make sure Git is installed: https://git-scm.com/
        pause
        exit /b 1
    )
    echo ✓ Git repository initialized
    echo.
    
    echo Adding files to repository...
    git add .
    if errorlevel 1 (
        echo ERROR: Failed to add files
        pause
        exit /b 1
    )
    echo ✓ Files added
    echo.
    
    echo Creating initial commit...
    git commit -m "Initial commit: Numerical methods for eigenvalue problems and polynomial root finding"
    if errorlevel 1 (
        echo ERROR: Failed to create commit
        echo.
        echo Note: If this is your first time using git, you may need to configure:
        echo   git config --global user.name "Your Name"
        echo   git config --global user.email "your.email@example.com"
        echo.
        echo Please run these commands and try again.
        pause
        exit /b 1
    )
    echo ✓ Initial commit created
    echo.
)

set /p REPO_URL="Enter your GitHub repository URL (e.g., https://github.com/username/repo-name.git): "

if "%REPO_URL%"=="" (
    echo ERROR: Repository URL cannot be empty
    pause
    exit /b 1
)

echo.
echo Step 1: Adding remote repository...
git remote remove origin 2>nul
git remote add origin %REPO_URL%
if errorlevel 1 (
    echo ERROR: Failed to add remote repository
    pause
    exit /b 1
)
echo ✓ Remote repository added
echo.

echo Step 2: Setting branch to main...
git branch -M main 2>nul
echo ✓ Branch set to main
echo.

echo Step 3: Pushing to GitHub...
echo This may require authentication...
git push -u origin main
if errorlevel 1 (
    echo.
    echo ERROR: Failed to push to GitHub
    echo.
    echo Possible reasons:
    echo - Authentication required (use GitHub CLI or Personal Access Token)
    echo - Repository doesn't exist or you don't have access
    echo - Network connection issues
    echo.
    echo For authentication, you can:
    echo 1. Use GitHub CLI: gh auth login
    echo 2. Use Personal Access Token in the URL
    echo 3. Use SSH instead of HTTPS
    pause
    exit /b 1
)

echo.
echo ========================================
echo Success! Repository uploaded to GitHub
echo ========================================
echo.
echo Your repository is now available at:
echo %REPO_URL%
echo.
pause

