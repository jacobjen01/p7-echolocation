# p7-echolocation
Repo for p7-echolocation

## Prerequisites
This system is designed for Linux only and requires Docker with Compose v2.

### Installing Docker and Docker Compose v2
1. Install Docker:
```bash
sudo apt update
sudo apt install docker.io
```

2. Add your user to the docker group (to run Docker without sudo):
```bash
sudo usermod -aG docker $USER
```

3. Install Docker Compose v2:
```bash
sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-x86_64" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose
```

4. **Important:** Log out and log back in (or restart) for the docker group membership to take effect.

5. Verify installation:
```bash
docker --version
docker compose version
```

If docker compose version does not return what you expect try:
```bash
# Add Docker's official GPG key:
sudo apt update
sudo apt install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

# Add the repository to Apt sources:
sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Signed-By: /etc/apt/keyrings/docker.asc
EOF

sudo apt update

sudo apt-get update
sudo apt-get install docker-compose-plugin
```

## Docker Setup
The whole system runs in a docker container. Follow these steps:

### 1. Build the Docker Images 
Before running for the first time, build the Docker image:
```bash
docker compose build
```

### 2. Start the Container
Regular:
```bash
docker compose up
```
Detached (headless):
```bash
docker compose up -d
```
Enter detached container:
```bash
docker exec -it p7-echolocation bash
```

### 3. Enable Display Support
To get GUI applications working in the container, run this command on a host terminal **after** the container is up:
```bash
xhost +local:root 
```

### 4. Test Display
To verify that the display is working, enter the container and test:
```bash
docker exec -it p7-echolocation bash
xeyes
```
This should show a pair of eyes. Press Ctrl+C to close it again.

### 5. Build ROS workspace
Inside container do:
```bash
colcon build
```

## Networking
The sensor box needs two networks set up correctly. A wireless network with internet access (if you want to be able to pull from github otherwise a local wireless network to ssh over is fine) and the wired internal network.

### Wireless network (wifi)
1. Get a wifi router and log into it in a browser by typing its ip in the search bar (or whatever lets you edit your specific routers settings) fx for our tplink router we wrote 192.168.1.1

2. reserve an ip for the jetson in the DHCP settings using its mac address, to ensure it always has the same ip (192.168.1.101). Also change the routers ip address in the LAN settings to 192.168.1.1

## Wired network (internal in jetson)
1. ssh into the Jetson by doing:
```bash
ssh -x gr762@192.168.1.101
```

2. Run:
```bash
sudo nmtui
```

3. Go to edit connection and edit the wired connection (probably called wired connection 1)

4. Since we need to be able to connect to both the lidar which has ip 192.168.0.7 by default and the spot which has ip 10.0.0.3 by default (if plugged into rear of spot) change ipv4 to manual and add the ips 192.168.0.101 and 10.0.0.101. Leave gateway empty. Now you should be able to do
```bash
ping 192.168.0.7
```
and
```bash
ping 10.0.0.3
```

## SSH into jetson
To ssh into the jetson nano connect to the tplink router and run the following command:
```bash
ssh -x gr762@192.168.1.101
```

## Connecting to the LiDAR
A config file (config/lidar.yaml) has been made to hold the args so we do not need to pass them every time. Instead of doing what is written later just do
```bash
ros2 launch p7_interfaces launch_lidar.launch.py
```

If it does not work make sure the network setup below is correct:

- Converter IP: 192.168.0.7 (TCP port 20108, baud 1000000)
- Set laptop/Jetson wired IP to 192.168.0.x, e.g. 192.168.0.100/24
- Start driver:
  ros2 run sllidar_ros2 sllidar_node --ros-args -p channel_type:=tcp -p tcp_ip:=192.168.0.7 -p tcp_port:=20108 -p frame_id:=laser -p angle_compensate:=true
- Save a point cloud:
  ros2 run p7_lidar scan_to_cloud   (Ctrl+C saves to lidar_data/lidar_cloud.ply)
The Jetson has a reserved ip in the router so no need to mess with your ipv4 settings and static ips
