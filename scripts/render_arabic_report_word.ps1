param([string]$InputDoc,[string]$OutputPdf)
$ErrorActionPreference='Stop'
$wordApp=New-Object -ComObject Word.Application
$wordApp.Visible=$false
$wordApp.DisplayAlerts=0
$openedDoc=$null
try {
 $openedDoc=$wordApp.Documents.Open($InputDoc,$false,$true,$false)
 $openedDoc.Repaginate()
 $openedDoc.ExportAsFixedFormat($OutputPdf,17)
 Write-Output ('Rendered pages: '+$openedDoc.ComputeStatistics(2))
} finally {
 if($null -ne $openedDoc){$openedDoc.Close(0);[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($openedDoc)}
 $wordApp.Quit()
 [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($wordApp)
}
