; The Windows setup program for simpipe (Inno Setup 6.3 or newer).
; build-setup.ps1 compiles it into dist\simpipe-<version>-windows-x86_64-setup.exe:
;
;   pwsh packaging/windows/build-setup.ps1
;
; Defines passed by build-setup.ps1 (ISCC /D<name>=<value>):
;   AppVersion      the version shown to users, e.g. 0.1.6 or 0.1.7-rc.1
;   NumericVersion  the same version as major.minor.patch, for the file version
;   StageDir        the release folder made by build-zip.ps1 (the zip's contents)
;   AssetsDir       the wizard artwork and license page made by make-setup-assets.py
;   ThirdPartyFile  THIRD-PARTY-LICENSES.txt with Inno Setup's notice appended
;   SignTool        (optional) the name of the ISCC /S sign tool; see sign.ps1
;
; Installation scope: by default simpipe is installed for the current user,
; without administrator rights, into %LOCALAPPDATA%\Programs\simpipe. The
; wizard offers an install for all users (into C:\Program Files\simpipe, after
; an administrator prompt), and so does /ALLUSERS on the command line.
;
; Command line (see https://jrsoftware.org/ishelp/topic_setupcmdline.htm):
;   /VERYSILENT /SUPPRESSMSGBOXES   install without any window
;   /DIR="D:\Tools\simpipe"         install into another folder
;   /TASKS="addtopath,desktopicon"  choose the tasks: addtopath (on by default)
;                                   puts simpipe on PATH, desktopicon (off by
;                                   default) adds a desktop shortcut;
;                                   /MERGETASKS="desktopicon" or "!addtopath"
;                                   changes one task and keeps the others
;   /ALLUSERS, /CURRENTUSER         install for all users, or for the current user
;   /LOG="file"                     write a log of the install
;
; Upgrades: the AppId below never changes, so a newer setup program replaces
; the installed version in place and keeps its folder, scope and tasks. An
; older setup program refuses to install over a newer version.

#if Ver < EncodeVer(6, 3, 0)
  #error Inno Setup 6.3 or newer is needed to build the simpipe setup program
#endif
#ifndef AppVersion
  #error Pass /DAppVersion=<version> (build-setup.ps1 does)
#endif
#ifndef NumericVersion
  #define NumericVersion AppVersion
#endif
#ifndef StageDir
  #error Pass /DStageDir=<the release folder made by build-zip.ps1>
#endif
#ifndef AssetsDir
  #error Pass /DAssetsDir=<the folder made by make-setup-assets.py>
#endif
#ifndef ThirdPartyFile
  #define ThirdPartyFile StageDir + "\THIRD-PARTY-LICENSES.txt"
#endif

; Never change the AppId: it ties every version to the one installed before.
#define AppGuid "EF631854-EA8A-40F5-9AD8-78117EB358CE"
#define AppIdBraced "{{" + AppGuid + "}"
#define UninstallKey "Software\Microsoft\Windows\CurrentVersion\Uninstall\{" + AppGuid + "}_is1"
#define Homepage "https://leondavi.github.io/simpipe"
#define Description "Cycle-level CPU and GPU micro-architecture simulator"

; The wizard artwork, one file per display scale; Setup picks the best fit.
#define A AssetsDir
#define WizardImages A + "\wizard-164x314.bmp," + A + "\wizard-202x386.bmp," + A + "\wizard-269x515.bmp," + A + "\wizard-336x643.bmp," + A + "\wizard-430x824.bmp," + A + "\wizard-534x1022.bmp"
#define SmallImages A + "\small-55.bmp," + A + "\small-58.bmp," + A + "\small-71.bmp," + A + "\small-77.bmp," + A + "\small-85.bmp," + A + "\small-97.bmp," + A + "\small-103.bmp," + A + "\small-116.bmp," + A + "\small-124.bmp," + A + "\small-143.bmp," + A + "\small-159.bmp"
#define SmallImagesDark A + "\small-dark-55.png," + A + "\small-dark-58.png," + A + "\small-dark-71.png," + A + "\small-dark-77.png," + A + "\small-dark-85.png," + A + "\small-dark-97.png," + A + "\small-dark-103.png," + A + "\small-dark-116.png," + A + "\small-dark-124.png," + A + "\small-dark-143.png," + A + "\small-dark-159.png"

[Setup]
AppId={#AppIdBraced}
AppName=simpipe
AppVersion={#AppVersion}
AppVerName=simpipe {#AppVersion}
AppPublisher=David Leon
AppPublisherURL={#Homepage}
AppSupportURL=https://github.com/leondavi/simpipe/issues
AppUpdatesURL=https://github.com/leondavi/simpipe/releases
AppContact=https://github.com/leondavi/simpipe/issues
AppComments={#Description}
AppCopyright=Copyright (C) David Leon. Licensed under the GNU GPL 3.0 or later.
VersionInfoVersion={#NumericVersion}.0
VersionInfoTextVersion={#AppVersion}
VersionInfoProductName=simpipe
VersionInfoProductVersion={#NumericVersion}.0
VersionInfoProductTextVersion={#AppVersion}
VersionInfoCompany=David Leon
VersionInfoDescription=simpipe {#AppVersion} setup

; Per user by default, with no administrator rights; all users from the
; wizard's first page or with /ALLUSERS. An upgrade keeps the scope of the
; installed version.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
UsePreviousPrivileges=yes
DefaultDirName={autopf}\simpipe
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
UsePreviousTasks=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0

; Add/Remove Programs (Settings > Apps > Installed apps).
UninstallDisplayName=simpipe
UninstallDisplayIcon={app}\simpipe.ico
; PATH changes are announced to Explorer and other programs at the end of the
; install and of the uninstall.
ChangesEnvironment=yes
CloseApplications=yes
RestartApplications=no
SetupLogging=yes

; The wizard: the modern style with the simpipe artwork, the welcome page,
; the license and a finish page that can open the app.
; Inno Setup 6.6 and newer follow the Windows light or dark mode.
#if Ver >= EncodeVer(6, 6, 0)
WizardStyle=modern dynamic
WizardImageFileDynamicDark={#WizardImages}
WizardSmallImageFileDynamicDark={#SmallImagesDark}
#else
WizardStyle=modern
#endif
WizardImageFile={#WizardImages}
WizardSmallImageFile={#SmallImages}
SetupIconFile={#StageDir}\simpipe.ico
DisableWelcomePage=no
LicenseFile={#AssetsDir}\license.rtf
ShowLanguageDialog=no

Compression=lzma2/ultra64
SolidCompression=yes
OutputDir=dist
OutputBaseFilename=simpipe-{#AppVersion}-windows-x86_64-setup

#ifdef SignTool
SignTool={#SignTool}
SignedUninstaller=yes
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
WelcomeLabel2=This will install [name/ver] on your computer: the simpipe command, the desktop app and the bundled benchmarks.%n%nsimpipe is a cycle-level CPU and GPU micro-architecture simulator. Click Next to continue.
FinishedLabel=Setup has finished installing [name] on your computer. Open it from the Start menu, or type simpipe in a new terminal, for example: simpipe run coremark

[CustomMessages]
english.PathGroup=Command line:
english.AddToPath=Add simpipe to the &PATH, so that the simpipe command works in every new terminal
english.LaunchApp=Open simpipe
english.NewerInstalled=simpipe %1 is already installed, which is newer than this setup program (simpipe %2).%n%nTo go back to version %2, uninstall simpipe first in Settings > Apps > Installed apps, then run this setup program again.

[Tasks]
Name: "addtopath"; Description: "{cm:AddToPath}"; GroupDescription: "{cm:PathGroup}"
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; An upgrade replaces the bundled examples as a whole, so that files dropped
; from a newer release do not linger. Only in a folder that holds simpipe.
Type: filesandordirs; Name: "{app}\examples"; Check: IsSimpipeFolder
; A desktop shortcut the user turned off on an upgrade.
Type: files; Name: "{autodesktop}\simpipe.lnk"; Tasks: not desktopicon

[Files]
; The same files as the zip: both programs, the examples, the completion
; script, the icon, README, CHANGELOG, LICENSE and the license notices.
Source: "{#StageDir}\*"; Excludes: "\THIRD-PARTY-LICENSES.txt"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#ThirdPartyFile}"; DestDir: "{app}"; DestName: "THIRD-PARTY-LICENSES.txt"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\simpipe"; Filename: "{app}\simpipe-ui.exe"; WorkingDir: "{app}"; IconFilename: "{app}\simpipe.ico"; Comment: "{#Description}"
Name: "{autodesktop}\simpipe"; Filename: "{app}\simpipe-ui.exe"; WorkingDir: "{app}"; IconFilename: "{app}\simpipe.ico"; Comment: "{#Description}"; Tasks: desktopicon

[Registry]
; Lets Run (Win+R) and Start find the desktop app by name.
Root: HKA; Subkey: "Software\Microsoft\Windows\CurrentVersion\App Paths\simpipe-ui.exe"; ValueType: string; ValueName: ""; ValueData: "{app}\simpipe-ui.exe"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Microsoft\Windows\CurrentVersion\App Paths\simpipe-ui.exe"; ValueType: string; ValueName: "Path"; ValueData: "{app}"

[Run]
Filename: "{app}\simpipe-ui.exe"; Description: "{cm:LaunchApp}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[Code]
const
  UserEnvKey = 'Environment';
  SystemEnvKey = 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';

// --- Versions: "0.1.6", "0.1.7-rc.1" (the suffix is ignored).

function CoreVersion(V: String): String;
var
  P: Integer;
begin
  P := Pos('-', V);
  if P > 0 then V := Copy(V, 1, P - 1);
  P := Pos('+', V);
  if P > 0 then V := Copy(V, 1, P - 1);
  Result := Trim(V);
end;

function NextVersionPart(var S: String): Integer;
var
  P: Integer;
begin
  P := Pos('.', S);
  if P = 0 then begin
    Result := StrToIntDef(S, 0);
    S := '';
  end else begin
    Result := StrToIntDef(Copy(S, 1, P - 1), 0);
    Delete(S, 1, P);
  end;
end;

// -1, 0 or 1 as A is older than, the same as or newer than B.
function CompareVersions(A, B: String): Integer;
var
  I, X, Y: Integer;
begin
  A := CoreVersion(A);
  B := CoreVersion(B);
  Result := 0;
  for I := 1 to 4 do begin
    X := NextVersionPart(A);
    Y := NextVersionPart(B);
    if X <> Y then begin
      if X > Y then Result := 1 else Result := -1;
      Exit;
    end;
  end;
end;

// --- A newer installed version blocks a downgrade, for either scope.

function NewerInstalled(RootKey: Integer; var Installed: String): Boolean;
begin
  Result := RegQueryStringValue(RootKey, '{#UninstallKey}', 'DisplayVersion', Installed)
    and (CompareVersions(Installed, '{#AppVersion}') > 0);
end;

function InitializeSetup(): Boolean;
var
  Installed: String;
begin
  Result := True;
  if NewerInstalled(HKCU, Installed) or NewerInstalled(HKLM64, Installed) then begin
    Log('simpipe ' + Installed + ' is installed, newer than {#AppVersion}: not downgrading');
    SuppressibleMsgBox(FmtMessage(CustomMessage('NewerInstalled'), [Installed, '{#AppVersion}']),
      mbCriticalError, MB_OK, IDOK);
    Result := False;
  end;
end;

function IsSimpipeFolder(): Boolean;
begin
  Result := FileExists(ExpandConstant('{app}\simpipe.exe'));
end;

// --- PATH: one entry for the install folder, in the user's PATH or, for an
// install for all users, in the system PATH. Every other entry is kept as it
// is, empty ones and their order included.

function SameDir(A, B: String): Boolean;
begin
  A := Trim(A);
  B := Trim(B);
  // A quoted entry ("C:\Tools\simpipe"); the checks are nested so that an
  // empty string is never indexed.
  if Length(A) > 1 then
    if (A[1] = '"') and (A[Length(A)] = '"') then
      A := Copy(A, 2, Length(A) - 2);
  Result := CompareText(RemoveBackslashUnlessRoot(A), RemoveBackslashUnlessRoot(B)) = 0;
end;

procedure UpdatePath(Dir: String; Present: Boolean);
var
  RootKey: Integer;
  Key, OldPath, NewPath, Rest, Item: String;
  P: Integer;
  Found, First: Boolean;
begin
  if IsAdminInstallMode then begin
    RootKey := HKLM;
    Key := SystemEnvKey;
  end else begin
    RootKey := HKCU;
    Key := UserEnvKey;
  end;
  if not RegQueryStringValue(RootKey, Key, 'Path', OldPath) then OldPath := '';

  // Split on ';' and drop the entries for Dir.
  NewPath := '';
  Found := False;
  First := True;
  Rest := OldPath;
  while True do begin
    P := Pos(';', Rest);
    if P = 0 then Item := Rest else Item := Copy(Rest, 1, P - 1);
    if (Item <> '') and SameDir(Item, Dir) then
      Found := True
    else if (OldPath <> '') then begin
      if not First then NewPath := NewPath + ';';
      NewPath := NewPath + Item;
      First := False;
    end;
    if P = 0 then Break;
    Delete(Rest, 1, P);
  end;

  if Present then begin
    if Found then Exit;  // already there: leave PATH exactly as it is
    if (NewPath = '') then
      NewPath := Dir
    else if NewPath[Length(NewPath)] = ';' then
      NewPath := NewPath + Dir
    else
      NewPath := NewPath + ';' + Dir;
  end else if not Found then
    Exit;

  if RegWriteExpandStringValue(RootKey, Key, 'Path', NewPath) then
    Log('PATH: ' + Key + ' updated (' + Dir + ' present: ' + IntToStr(Ord(Present)) + ')')
  else
    Log('PATH: could not write ' + Key);
end;

// --- An earlier install by the PowerShell script (scripts/install.ps1) in
// %LOCALAPPDATA%\simpipe would leave a second simpipe on PATH and share the
// Start menu entry: its own uninstaller removes it before this install,
// keeping the Python environment of Python mode (-KeepPython), which this
// install goes on using.

procedure RemoveScriptInstall();
var
  Dir: String;
  Code: Integer;
begin
  Dir := ExpandConstant('{localappdata}\simpipe');
  if SameDir(Dir, ExpandConstant('{app}')) then Exit;
  if not (FileExists(Dir + '\simpipe.exe') and FileExists(Dir + '\uninstall.ps1')) then Exit;
  Log('removing the earlier script install in ' + Dir);
  if not Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
      '-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + Dir + '\uninstall.ps1" -KeepPython',
      ExpandConstant('{tmp}'), SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
    Log('the earlier script install could not be removed (code ' + IntToStr(Code) + ')');
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  App: String;
begin
  if CurStep = ssInstall then
    RemoveScriptInstall()
  else if CurStep = ssPostInstall then begin
    App := ExpandConstant('{app}');
    // An upgrade into another folder: the old folder leaves PATH.
    if (WizardForm.PrevAppDir <> '') and not SameDir(WizardForm.PrevAppDir, App) then
      UpdatePath(WizardForm.PrevAppDir, False);
    UpdatePath(App, WizardIsTaskSelected('addtopath'));
  end;
end;

// --- Python mode: the private Python environment that `simpipe python
// enable` made goes with simpipe. Saved architectures are kept. Run before
// the files are removed, while simpipe.exe is still there.

procedure RemovePythonMode();
var
  Exe: String;
  Code: Integer;
begin
  Exe := ExpandConstant('{app}\simpipe.exe');
  if not FileExists(Exe) then Exit;
  if not Exec(Exe, 'python disable --remove --yes', '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
    Log('the Python environment could not be removed (code ' + IntToStr(Code) + ')');
  // The OpenCL support environment (`simpipe opencl enable`) goes too.
  if not Exec(Exe, 'opencl disable --remove --yes', '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
    Log('the OpenCL environment could not be removed (code ' + IntToStr(Code) + ')');
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    RemovePythonMode()
  else if CurUninstallStep = usPostUninstall then
    UpdatePath(ExpandConstant('{app}'), False);
end;
