"""
scripts/00_check_environment.py
Vérifie que tout est bien installé
À exécuter EN PREMIER
"""

import sys
import subprocess

def check_python():
    print(f"Python version: {sys.version}")
    if sys.version_info >= (3, 8):
        print("✅ Python 3.8+ OK")
        return True
    else:
        print("❌ Python 3.8+ requis")
        return False

def check_packages():
    packages = ['pandas', 'numpy', 'sklearn', 'matplotlib', 'seaborn', 'joblib']
    print("\n📦 Vérification des packages :")
    all_ok = True
    
    for pkg in packages:
        try:
            __import__(pkg)
            print(f"   ✅ {pkg}")
        except ImportError:
            print(f"   ❌ {pkg}")
            all_ok = False
    return all_ok

def test_sklearn():
    try:
        from sklearn.svm import SVC
        print("   ✅ sklearn.svm.SVC importé")
        return True
    except:
        print("   ❌ Erreur import SVC")
        return False

if __name__ == "__main__":
    print("="*50)
    print("VÉRIFICATION DE L'ENVIRONNEMENT")
    print("="*50)
    
    python_ok = check_python()
    packages_ok = check_packages()
    svm_ok = test_sklearn()
    
    if python_ok and packages_ok and svm_ok:
        print("\n✅ TOUT EST PRÊT !")
        print("🚀 Vous pouvez passer au script 01")
    else:
        print("\n❌ Problème détecté. Vérifiez les installations.")