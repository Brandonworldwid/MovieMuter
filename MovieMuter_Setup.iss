[Setup]
AppId={{7E8C2E4B-9D1A-4F62-B35A-8C4D5E6F7A8B}
AppName=MovieMuter
AppVersion=3.3.0
VersionInfoVersion=3.3.0.0
AppPublisher=MovieMuter Contributors
LicenseFile=LICENSE
DefaultDirName={autopf}\MovieMuter
DefaultGroupName=MovieMuter
OutputDir=Output
OutputBaseFilename=MovieMuter_Setup
Compression=lzma
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=force
SetupIconFile=Logo.ico

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Clean legacy loose .py files, old bundled settings.json, and stale _internal binaries on upgrade
; (Never touches user data in %LOCALAPPDATA%\MovieMuter)
Type: files; Name: "{app}\*.py"
Type: files; Name: "{app}\settings.json"
Type: filesandordirs; Name: "{app}\_internal"

[Files]
; Copies the built executables and PyInstaller dependencies
Source: "dist\gui_muter\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

; Single source of truth for installed version detection
Source: "version.json"; DestDir: "{app}"; Flags: ignoreversion

; Application icon
Source: "Logo.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\MovieMuter"; Filename: "{app}\gui_muter.exe"
Name: "{autodesktop}\MovieMuter"; Filename: "{app}\gui_muter.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\gui_muter.exe"; Description: "{cm:LaunchProgram,MovieMuter}"; Flags: nowait postinstall skipifsilent
