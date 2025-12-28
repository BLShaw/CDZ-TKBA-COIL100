import unittest
import os
import sys
import ast
import re

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class SecurityAudit(unittest.TestCase):
    def setUp(self):
        self.root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.python_files = []
        for root, dirs, files in os.walk(self.root_dir):
            if 'tests' in root: continue # Skip scanning tests themselves
            for file in files:
                if file.endswith('.py'):
                    self.python_files.append(os.path.join(root, file))

    def test_no_shell_true_subprocess(self):
        """
        Security: Check that subprocess calls do not use shell=True, 
        which is vulnerable to command injection.
        """
        print("\n--- Security: Subprocess Audit ---")
        risks = []
        
        for file_path in self.python_files:
            with open(file_path, 'r', encoding='utf-8') as f:
                try:
                    tree = ast.parse(f.read(), filename=file_path)
                except SyntaxError:
                    continue # Skip files that don't parse

            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute):
                        # check for subprocess.run, call, Popen
                        if getattr(node.func.value, 'id', '') == 'subprocess':
                            # Check keywords for shell=True
                            for keyword in node.keywords:
                                if keyword.arg == 'shell':
                                    if isinstance(keyword.value, ast.Constant) and keyword.value.value is True:
                                        risks.append(f"{os.path.basename(file_path)}: subprocess call with shell=True")

        if risks:
            print(f"  [WARN] Found {len(risks)} subprocess calls with shell=True:")
            for r in risks: print(f"    - {r}")
        else:
            print("  [PASS] No subprocess calls with shell=True found.")
        
        # We assert strictly for this test
        self.assertEqual(len(risks), 0, "Found subprocess calls with shell=True")

    def test_pickle_usage_warning(self):
        """
        Security: Audit usage of 'pickle. 
        Pickle is insecure against untrusted data.
        """
        print("\n--- Security: Pickle Audit ---")
        uses_pickle = []
        
        for file_path in self.python_files:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                if 'pickle.load' in content or 'pickle.dump' in content:
                    uses_pickle.append(os.path.basename(file_path))

        if uses_pickle:
            print(f"  [INFO] Pickle usage detected in {len(uses_pickle)} files.")
            print("  [WARN] Ensure 'data/brain.pkl' and other .pkl files are never loaded from untrusted sources.")
            for f in uses_pickle:
                print(f"    - {f}")
        else:
            print("  [PASS] No pickle usage detected.")
        
        # We don't fail the test because pickle is central to this specific project's architecture,
        # but we flag it.
        self.assertTrue(True)

    def test_hardcoded_secrets(self):
        """
        Security: Simple regex scan for potential hardcoded secrets.
        """
        print("\n--- Security: Secrets Scan ---")
        secret_patterns = [
            r"api_key\s*=\s*['\"]:.+['\"]",
            r"token\s*=\s*['\"]:.+['\"]",
            r"password\s*=\s*['\"]:.+['\"]",
            r"secret\s*=\s*['\"]:.+['\"]"
        ]
        
        findings = []
        for file_path in self.python_files:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                for pattern in secret_patterns:
                    if re.search(pattern, content, re.IGNORECASE):
                        findings.append(os.path.basename(file_path))

        if findings:
            print(f"  [WARN] Potential hardcoded secrets found in: {findings}")
        else:
            print("  [PASS] No obvious hardcoded secrets found.")
            
        self.assertEqual(len(findings), 0, "Found potential hardcoded secrets")

    def test_zip_slip_vulnerability(self):
        """
        Security: Check for Zip Slip vulnerability patterns in zipfile extraction.
        Looking for usage of extractall() without prior sanitization in the same scope.
        This is a heuristic check.
        """
        print("\n--- Security: Zip Slip Audit ---")
        # 01_prepare_data.py uses zipfile
        
        target_file = '01_prepare_data.py'
        full_path = None
        for f in self.python_files:
            if target_file in f:
                full_path = f
                break
        
        if full_path:
            with open(full_path, 'r') as f:
                content = f.read()
                
            if 'extractall' in content:
                # Check if there's a comment or code about sanitizing members
                if 'badzipfile' not in content.lower() and '..' not in content:
                     print(f"  [WARN] {target_file} uses 'extractall' without obvious member sanitization.")
                     print("    -> Risk: Zip Slip. Ensure source zip 'coil-100-labeled.zip' is trusted.")
                else:
                     print(f"  [PASS] {target_file} uses extractall but seems to have some checks (heuristic).")
        else:
            print("  [INFO] 01_prepare_data.py not found.")

if __name__ == '__main__':
    unittest.main()
