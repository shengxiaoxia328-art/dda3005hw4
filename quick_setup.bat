@echo off
chcp 65001 >nul
echo ========================================
echo Quick Git Setup and Upload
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

REM Check if git repository exists, if not initialize it
if not exist .git (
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
    echo ✓ Files added
    echo.
    
    echo Step 3: Creating initial commit...
    git commit -m "Initial commit: Numerical methods for eigenvalue problems and polynomial root finding"
    if errorlevel 1 (
        echo.
        echo ERROR: Failed to create commit
        echo.
        echo This might be because Git is not configured.
        echo Please run these commands first:
        echo.
        echo   git config --global user.name "Your Name"
        echo   git config --global user.email "your.email@example.com"
        echo.
        pause
        exit /b 1
    )
    echo ✓ Initial commit created
    echo.
) else (
    echo Git repository already exists.
    echo.
)

echo ========================================
echo Repository is ready!
echo ========================================
echo.
echo Next: Create a repository on GitHub, then run upload_to_github.bat
echo Or enter your GitHub repository URL now:
echo.
set /p REPO_URL="GitHub repository URL (or press Enter to skip): "

if not "%REPO_URL%"=="" (
    echo.
    echo Adding remote repository...
    git remote remove origin 2>nul
    git remote add origin %REPO_URL%
    if errorlevel 1 (
        echo ERROR: Failed to add remote repository
        pause
        exit /b 1
    )
    echo ✓ Remote repository added
    echo.
    
    echo Setting branch to main...
    git branch -M main 2>nul
    echo ✓ Branch set to main
    echo.
    
    echo Pushing to GitHub...
    echo (This may require authentication)
    echo.
    git push -u origin main
    if errorlevel 1 (
        echo.
        echo ERROR: Failed to push to GitHub
        echo.
        echo This usually means authentication is required.
        echo See GITHUB_UPLOAD_GUIDE.md for authentication options.
        echo.
    ) else (
        echo.
        echo ========================================
        echo Success! Repository uploaded to GitHub
        echo ========================================
        echo.
        echo Your repository is available at:
        echo %REPO_URL%
        echo.
    )
)

pause

