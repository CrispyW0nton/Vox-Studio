; Vox Studio installer (Inno Setup 6).
; Built by CI: ISCC /DAppVersion=2.0.0 /DBuildDir=C:\_b\voxstudio\r\Release installer\VoxStudio.iss
; Per-user install (no administrator rights needed): the app goes to %LOCALAPPDATA%\Programs\Vox Studio and the
; engine sidecars to %LOCALAPPDATA%\VoxStudio, where the app looks for them.

#ifndef AppVersion
  #define AppVersion "2.0.0"
#endif
#ifndef BuildDir
  #define BuildDir "C:\_b\voxstudio\r\Release"
#endif
#define Repo ".."

[Setup]
AppId={{6E7C1F3A-9B52-4D0E-A8C4-5F1D2B7E9A31}
AppName=Vox Studio
AppVersion={#AppVersion}
AppVerName=Vox Studio {#AppVersion}
AppPublisher=CrispyW0nton
AppPublisherURL=https://github.com/CrispyW0nton/Vox-Studio
AppSupportURL=https://github.com/CrispyW0nton/Vox-Studio/issues
AppUpdatesURL=https://github.com/CrispyW0nton/Vox-Studio/releases
DefaultDirName={autopf}\Vox Studio
DefaultGroupName=Vox Studio
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile={#Repo}\LICENSE
SetupIconFile={#Repo}\resources\windows\VoxStudio.ico
UninstallDisplayIcon={app}\VoxStudio.exe
WizardStyle=modern
Compression=lzma2/ultra64
SolidCompression=yes
OutputDir=Output
OutputBaseFilename=VoxStudio-Setup-{#AppVersion}

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
; The application, its Qt runtime and libraries (tests, symbols and build leftovers excluded).
Source: "{#BuildDir}\*"; DestDir: "{app}"; \
    Excludes: "*.pdb,*.ilk,*.exp,*.lib,*Tests.exe,VoxStudioRvcNativeSmoke.exe,CTestTestfile.cmake,*.vcxproj*"; \
    Flags: ignoreversion recursesubdirs createallsubdirs
; Setup helpers: model download and the local VoxCPM2 runtime.
Source: "{#Repo}\tools\fetch_models.ps1"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "{#Repo}\tools\install_voxcpm_runtime.ps1"; DestDir: "{app}\tools"; Flags: ignoreversion
Source: "{#Repo}\third_party\voxcpm_sidecar\runtime_requirements.txt"; DestDir: "{app}\third_party\voxcpm_sidecar"; Flags: ignoreversion
Source: "{#Repo}\models\manifest.json"; DestDir: "{app}\models"; Flags: ignoreversion
Source: "{#Repo}\models\licenses\*"; DestDir: "{app}\models\licenses"; Flags: ignoreversion
Source: "{#Repo}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Repo}\LICENSING.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Repo}\NOTICE.md"; DestDir: "{app}"; Flags: ignoreversion

#include "voxcpm_sidecar.iss"
#include "rvc_sidecar.iss"
#include "performance_mirror_sidecar.iss"

[Icons]
Name: "{group}\Vox Studio"; Filename: "{app}\VoxStudio.exe"
Name: "{group}\Download voice models"; Filename: "powershell.exe"; \
    Parameters: "-NoProfile -ExecutionPolicy Bypass -NoExit -File ""{app}\tools\fetch_models.ps1"""; \
    IconFilename: "{app}\VoxStudio.exe"
Name: "{group}\Set up the local VoxCPM2 engine"; Filename: "powershell.exe"; \
    Parameters: "-NoProfile -ExecutionPolicy Bypass -NoExit -File ""{app}\tools\install_voxcpm_runtime.ps1"""; \
    IconFilename: "{app}\VoxStudio.exe"
Name: "{group}\Uninstall Vox Studio"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Vox Studio"; Filename: "{app}\VoxStudio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\VoxStudio.exe"; Description: "Launch Vox Studio"; Flags: nowait postinstall skipifsilent
Filename: "powershell.exe"; \
    Parameters: "-NoProfile -ExecutionPolicy Bypass -NoExit -File ""{app}\tools\fetch_models.ps1"""; \
    Description: "Download the local voice models now (about 20 GB; also in the Start menu)"; \
    Flags: nowait postinstall unchecked skipifsilent
Filename: "powershell.exe"; \
    Parameters: "-NoProfile -ExecutionPolicy Bypass -NoExit -File ""{app}\tools\install_voxcpm_runtime.ps1"""; \
    Description: "Set up the local VoxCPM2 engine (NVIDIA GPU, needs uv; also in the Start menu)"; \
    Flags: nowait postinstall unchecked skipifsilent
