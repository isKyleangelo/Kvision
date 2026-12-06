param(
    [string]$Python = ".venv/Scripts/python.exe",
    [string]$CMake = "cmake",
    [string]$Generator = "Visual Studio 18 2026",
    [int]$Jobs = 6
)

$ErrorActionPreference = "Stop"
$version = "4.12.0"
$root = (New-Item -ItemType Directory -Force ".cache/surf").FullName.Replace('\', '/')
$pythonPath = (Resolve-Path $Python).Path
$numpyPath = & $pythonPath -c "import numpy; print(numpy.get_include())"
if ($LASTEXITCODE -ne 0) { throw "Install the base requirements first." }

foreach ($name in @("opencv", "opencv_contrib")) {
    $source = Join-Path $root $name
    if (!(Test-Path (Join-Path $source ".git"))) {
        git clone --depth 1 --branch $version "https://github.com/opencv/$name.git" $source
        if ($LASTEXITCODE -ne 0) { throw "Could not clone $name $version." }
    }
}

$target = "$root/install"
$build = Join-Path $root "build"
& $CMake -S (Join-Path $root "opencv") -B $build -G $Generator -A x64 `
    "-DOPENCV_EXTRA_MODULES_PATH=$root/opencv_contrib/modules" `
    "-DOPENCV_ENABLE_NONFREE=ON" "-DBUILD_LIST=core,imgproc,imgcodecs,videoio,python3,features2d,xfeatures2d" `
    "-DPYTHON3_EXECUTABLE=$pythonPath" "-DPYTHON3_NUMPY_INCLUDE_DIRS=$numpyPath" `
    "-DOPENCV_PYTHON3_INSTALL_PATH=$target/python" "-DCMAKE_INSTALL_PREFIX=$target" `
    "-DBUILD_SHARED_LIBS=OFF" "-DBUILD_TESTS=OFF" "-DBUILD_PERF_TESTS=OFF" `
    "-DBUILD_opencv_apps=OFF" "-DWITH_IPP=OFF" "-DWITH_OPENCL=OFF" "-DWITH_FFMPEG=OFF" "-DWITH_MSMF=OFF"
if ($LASTEXITCODE -ne 0) { throw "OpenCV CMake configuration failed." }
& $CMake --build $build --target INSTALL --config Release --parallel $Jobs
if ($LASTEXITCODE -ne 0) { throw "OpenCV build/install failed." }

$env:PYTHONPATH = "$target/python"
& $pythonPath -c "import cv2; print(cv2.__file__); print(cv2.xfeatures2d.SURF_create(400)); print(cv2.xfeatures2d.SURF_create(hessianThreshold=400,upright=True))"
if ($LASTEXITCODE -ne 0) { throw "SURF detector probe failed." }
Write-Output "The app will use the isolated SURF binding from $target/python."
