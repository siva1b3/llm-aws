

ansible -i inventory.ini ec2 -m ping


ansible -i inventory.ini ec2 -a "sudo apt update"


ansible-playbook -i inventory.ini apt-update.yaml

ansible-playbook -i inventory.ini packages.yaml






ansible -i inventory.ini ec2 -b -m ansible.builtin.apt -a "update_cache=yes"




sudo apt update
sudo apt install gh -y


gh --version



gh auth login



git config --global user.name "siva_naga_babu"
git config --global user.email "siva_naga_babu@office.com"
# git config --global init.defaultBranch main


git config --global --list

gh auth status





sudo apt update
sudo apt install gh -y

git --version
gh --version

gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git

git config --global user.name "YOUR_NAME"
git config --global user.email "YOUR_GITHUB_EMAIL"
git config --global init.defaultBranch main

gh auth status
gh repo list